
import time
import torch
from torch.utils.data import TensorDataset, DataLoader
from src.util import *
import pandas as pd
import numpy as np


def evaluate_m3(model, args, val_or_test, state_size, item_num, device, div_rl_embedding,
                eval_sessions=None, embds_sim = None, avg_sim = None):
    """
    Multi-objective evaluation function (Accuracy + Novelty + Diversity)
    
    Args:
        model: The model to evaluate
        args: Arguments containing dataset and paths
        val_or_test: 'val' or 'test'
        state_size: Maximum state size
        item_num: Total number of items
        device: CUDA device
        div_rl_embedding: Diversity embedding matrix
        eval_sessions: Pre-loaded evaluation sessions
        embds_sim: Item similarity matrix for diversity calculation
        avg_sim: Average similarity value
        
    Returns:
        val_acc: Validation accuracy score
    """
    start_time = time.time()
    topk = [5, 10, 20]
    reward_click = args.r_click
    reward_buy = args.r_buy
    if val_or_test == "val":
        eval_sessions = pd.read_pickle(args.data_path + 'sampled_val.df').head(12000)
        print(len(eval_sessions))
    else:
        eval_sessions = eval_sessions
        with open(args.data_path + 'less_popular_items.pkl', 'rb') as f:
                less_popular_items = pickle.load(f)
        
    sess_ids = eval_sessions.session_id
    eval_ids = eval_sessions.session_id.unique()
    groups = eval_sessions.groupby('session_id')
    batch = 20
    evaluated = 0
    total_clicks = 0.0
    hit_clicks = [0, 0, 0]
    ndcg_clicks = [0, 0, 0]
    all_top_20 = []
    model.eval()
    while evaluated < len(eval_ids):
        states, len_states, logged_actions, actions, rewards, acc_rewards, nov_rewards = [], [], [], [], [], [], []
        div_rewards = []
        for i in range(batch):
            if evaluated == len(eval_ids):
                break
            id = eval_ids[evaluated]
            group = groups.get_group(id)
            history = []
            for index, row in group.iterrows():
                state = list(history)[-10:]
                if len(state) == 0:
                    acc_rewards.append([1,-1,-1,-1,-1,-1,-1,-1,-1,-1])
                else:
                    r = [i for i in range(len(state), 0, -1)]
                    r.extend([-1] * (10 - len(state)))
                    acc_rewards.append(r)
                len_states.append(state_size if len(state) >= state_size else 1 if len(state) == 0 else len(state))
                
                nov_state_pos = np.in1d(state, less_popular_items).astype(int).tolist()
                avg_nov = sum(nov_state_pos) / (1 if len(state) == 0 else len(state))
                if avg_nov > 0.2:
                    nov_r = 1
                else:
                    nov_r = 0
                nov_action_pos = nov_state_pos[1:]
                nov_action_pos.append(nov_r)
                nov_action_rtg = [sum(nov_action_pos[i:]) for i in range(len(state))]
                nov_action_rtg.extend([0] * (10 - len(state)))
                nov_rewards.append(nov_action_rtg)
                
                items = state
                items_sim = embds_sim.take(items, 0).take(items, 1)
                sa = []
                saa = []
                if len(items) in [0,1]:
                    saa = [avg_sim, -1, -1, -1, -1, -1, -1, -1, -1, -1]
                else:
                    for j in range(1, len(items)):
                        sj = items_sim.take([k for k in range(j + 1)], 0).take([k for k in range(j + 1)], 1).sum() - j - 1
                        sj = sj / j / (j + 1)
                        sa.append(sj)
                    saa.append(sa[-1])
                    for j in range(1, len(items)):
                        if j == len(items)-1:
                            saa.append(sa[- 1] - sa[j - 2])
                        else:
                            saa.append(sa[- 1] - sa[j - 1])
                    saa.extend([-1] * (10 - len(saa)))
                div_rewards.append(saa)
                
                state = pad_history(state, state_size, item_num)
                states.append(state)
                action = row['item_id']
                is_buy = row['is_buy']
                reward = reward_buy if is_buy == 1 else reward_click
                total_clicks += 1.0
                actions.append(action)
                ss = state[1:]
                ss.append(item_num)
                logged_actions.append(ss)
                rewards.append(reward)
                history.append(row['item_id'])
            evaluated += 1
        states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
        logged_actions = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in logged_actions]).long()
        len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
        acc_rewards = torch.FloatTensor(acc_rewards)
        acc_rewards = acc_rewards.unsqueeze(-1)
        nov_rewards = torch.FloatTensor(nov_rewards)
        nov_rewards = nov_rewards.unsqueeze(-1)
        div_rewards = torch.FloatTensor(div_rewards)
        div_rewards = div_rewards.unsqueeze(-1)
        
        preds = model.forward_eval(states.to(device).long(),
                                    logged_actions.to(device).long(),
                                    len_states.to(device).long(),
                                   acc_rewards.to(device).float(),
                                   nov_rewards.to(device).float(),
                                   div_rewards.to(device).float())
        sorted_list = np.argsort(preds.tolist())
        actions = np.array(actions)
        calculate_hr_ng(sorted_list, topk, actions, rewards, hit_clicks, ndcg_clicks)

        top_20 = sorted_list[:, -20:].tolist()
        all_top_20 += top_20

        del states
        del len_states
        torch.cuda.empty_cache()

    val_acc = 0

    if args.dataset in ['retail_rocket','rc15']:
        cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
        all_top_20,
        item_num,
        args.data_path
    )
    sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
        sess_ids,
        all_top_20
    )

    for i in range(len(topk)):
        hr_click = hit_clicks[i] / total_clicks
        ng_click = ndcg_clicks[i] / total_clicks
        val_acc = val_acc + hr_click + ng_click
        print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
    print('#########################################################################')
    if args.dataset in ['retail_rocket','rc15']:
        print('coverage of top 1 predictions: %f' % cov1)
        print('coverage of top 5 predictions: %f' % cov5)
        print('coverage of top 10 predictions: %f' % cov10)
        print('coverage of top 20 predictions: %f' % cov20)
        print('#########################################################################')
        print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
        print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
        print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
        print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
        print('#########################################################################')
    print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
    print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
    print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
    print('#########################################################################')
    print('total time needed for the evaluation : ', time.time() - start_time)
    print('#########################################################################')
    return val_acc


def evaluate_m3_acce(model, args, val_or_test, state_size, item_num, device, div_rl_embedding,
                eval_sessions=None, embds_sim = None, avg_sim = None):
    """
    Accelerated multi-objective evaluation function using pre-computed data
    
    Args:
        model: The model to evaluate
        args: Arguments containing dataset and paths
        val_or_test: 'val' or 'test'
        state_size: Maximum state size
        item_num: Total number of items
        device: CUDA device
        div_rl_embedding: Diversity embedding matrix
        eval_sessions: Pre-loaded evaluation sessions
        embds_sim: Item similarity matrix (not used in accelerated version)
        avg_sim: Average similarity value (not used in accelerated version)
        
    Returns:
        val_acc: Validation accuracy score
    """
    start_time = time.time()
    topk = [5, 10, 20]
    sess_ids = eval_sessions.session_id
    batch = 300
    total_clicks = 0.0
    hit_clicks = [0, 0, 0]
    ndcg_clicks = [0, 0, 0]
    all_top_20 = []
    model.eval()
    states = np.load(args.data_path + 'test_states.npy', allow_pickle=True)
    len_states = np.load(args.data_path + 'test_len_states.npy', allow_pickle=True)
    actions = np.load(args.data_path + 'test_actions.npy', allow_pickle=True)
    logged_actions = np.load(args.data_path + 'test_logged_actions.npy', allow_pickle=True)
    acc_rewards = np.load(args.data_path + 'test_acc_rewards.npy', allow_pickle=True)
    nov_rewards = np.load(args.data_path + 'test_nov_rewards.npy', allow_pickle=True)
    div_rewards = np.load(args.data_path + 'test_div_rewards.npy', allow_pickle=True)

    total_clicks = len(states)
    print(total_clicks)

    states = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in states]).long()
    len_states = torch.from_numpy(np.fromiter(len_states, dtype=np.long)).long()
    actions = torch.from_numpy(np.fromiter(actions, dtype=np.long)).long()
    logged_actions = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in logged_actions]).long()
    acc_rewards = torch.stack([torch.from_numpy(np.array(i, dtype=np.float)) for i in acc_rewards]).float()
    nov_rewards = torch.stack([torch.from_numpy(np.array(i, dtype=np.float)) for i in nov_rewards]).float()
    div_rewards = torch.stack([torch.from_numpy(np.array(i, dtype=np.float)) for i in div_rewards]).float()

    test_data = TensorDataset(states, len_states, actions, logged_actions,
                              acc_rewards, nov_rewards, div_rewards)
    test_loader = DataLoader(test_data, shuffle=False, num_workers = 8, batch_size=batch, drop_last=False)
    for bz, [state, len_state, action, logged_action,
             acc_reward, nov_reward, div_reward] in enumerate(test_loader):
        state = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in state]).long()
        logged_action = torch.stack([torch.from_numpy(np.array(i, dtype=np.long)) for i in logged_action]).long()
        len_state = torch.from_numpy(np.fromiter(len_state, dtype=np.long)).long()
        acc_reward = torch.FloatTensor(acc_reward)
        acc_reward = acc_reward.unsqueeze(-1)
        nov_reward = torch.FloatTensor(nov_reward)
        nov_reward = nov_reward.unsqueeze(-1)
        div_reward = torch.FloatTensor(div_reward)
        div_reward = div_reward.unsqueeze(-1)

        preds = model.forward_eval(state.to(device).long(),
                                    logged_action.to(device).long(),
                                    len_state.to(device).long(),
                                   acc_reward.to(device).float(),
                                   nov_reward.to(device).float(),
                                   div_reward.to(device).float())

        sorted_list = torch.argsort(preds, dim=-1).cpu().numpy()
        action = np.array(action)
        calculate_hit_acce(sorted_list, topk, action, hit_clicks, ndcg_clicks)

        top_20 = sorted_list[:, -20:].tolist()
        all_top_20 += top_20

        del state
        del len_state
        torch.cuda.empty_cache()

    val_acc = 0

    if args.dataset in ['retail_rocket','rc15']:
        cov1, cov5, cov10, cov20, nov_cov1, nov_cov5, nov_cov10, nov_cov20 = eval_cov_nov_cov(
        all_top_20,
        item_num,
        args.data_path
    )
    sess_avg_num_rpts_5, sess_avg_num_rpts_10, sess_avg_num_rpts_20 = calculate_session_repetitions(
        sess_ids,
        all_top_20
    )

    for i in range(len(topk)):
        hr_click = hit_clicks[i] / total_clicks
        ng_click = ndcg_clicks[i] / total_clicks
        val_acc = val_acc + hr_click + ng_click
        print('~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~')
        print('clicks hr ndcg @ %d : %f, %f' % (topk[i], hr_click, ng_click))
    print('#########################################################################')
    if args.dataset in ['retail_rocket','rc15']:
        print('coverage of top 1 predictions: %f' % cov1)
        print('coverage of top 5 predictions: %f' % cov5)
        print('coverage of top 10 predictions: %f' % cov10)
        print('coverage of top 20 predictions: %f' % cov20)
        print('#########################################################################')
        print('coverage on novel items of top 1 predictions: %f' % nov_cov1)
        print('coverage on novel items of top 5 predictions: %f' % nov_cov5)
        print('coverage on novel items of top 10 predictions: %f' % nov_cov10)
        print('coverage on novel items of top 20 predictions: %f' % nov_cov20)
        print('#########################################################################')
    print('average number of repetitions in top 5: %f' % sess_avg_num_rpts_5)
    print('average number of repetitions in top 10: %f' % sess_avg_num_rpts_10)
    print('average number of repetitions in top 20: %f' % sess_avg_num_rpts_20)
    print('#########################################################################')
    print('total time needed for the evaluation : ', time.time() - start_time)
    print('#########################################################################')
    return val_acc
