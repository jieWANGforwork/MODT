import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import time
import torch
import torch.nn as nn
import argparse
import setproctitle

from src.util import *
from models.SASRecModules import *
from models.MoTrans import MultiobjectiveDecisionTransformer

setproctitle.setproctitle('MODT4R')


class MODT(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, dropout, device, variant, num_heads=1):
        super(MODT, self).__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.device = device
        
        self.item_embeddings = nn.Embedding(
            num_embeddings=item_num + 1,
            embedding_dim=hidden_size,
        )
        nn.init.normal_(self.item_embeddings.weight, 0, 0.01)
        
        self.positional_embeddings = nn.Embedding(
            num_embeddings=state_size,
            embedding_dim=hidden_size
        )
        nn.init.normal_(self.positional_embeddings.weight, 0, 0.01)

        # User State Transformer Module
        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)
        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)
        self.s_fc = nn.Linear(hidden_size, item_num)

        # MoTrans Module (Multi-Objective Transformer)
        self.DT = MultiobjectiveDecisionTransformer(
            state_dim=1,
            act_dim=item_num,
            max_length=10,
            max_ep_len=10,
            hidden_size=hidden_size,
            n_layer=variant['n_layer'],
            n_head=variant['n_head'],
            n_inner=4 * variant['embed_dim'],
            activation_function=variant['activation_function'],
            n_positions=1024,
            resid_pdrop=variant['dropout'],
            attn_pdrop=variant['dropout'],
        )

        self.return_embeddings = nn.Embedding(
            num_embeddings=state_size,
            embedding_dim=hidden_size,
        )

    def forward(self, states, len_states, actions, acc_rewards, nov_rewards, div_rewards):
        inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze()
        supervised_output = self.s_fc(state_hidden)

        action_target = torch.clone(actions)
        actions = self.item_embeddings(actions) * self.item_embeddings.embedding_dim ** 0.5
        rtg = self.return_embeddings(torch.arange(self.state_size).to(self.device))
        rtg = rtg.unsqueeze(0).repeat(states.shape[0], 1, 1).to(self.device)
        timesteps = torch.arange(self.state_size).to(self.device)
        attention_mask = mask.squeeze()
        
        _, action_preds, reward_preds = self.DT.forward(
            seq, actions, acc_rewards, nov_rewards, div_rewards, rtg, timesteps, attention_mask=attention_mask,
        )

        act_dim = action_preds.shape[2]
        action_preds = action_preds.reshape(-1, act_dim)[attention_mask.reshape(-1) > 0]
        action_target = action_target.reshape(-1)[attention_mask.reshape(-1) > 0]

        reward_preds = reward_preds[:,1:].reshape(-1, 3)[attention_mask[:,1:].reshape(-1) > 0]
        reward_target = torch.stack((acc_rewards, nov_rewards, div_rewards), dim=2)[:,:-1]
        reward_target = reward_target.reshape(-1, 3)[attention_mask[:,1:].reshape(-1) > 0]

        return supervised_output, action_preds, action_target, reward_preds, reward_target

    def forward_eval(self, states, logged_actions, len_states, acc_rewards, nov_rewards, div_rewards):
        inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        seq = self.emb_dropout(inputs_emb)
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        seq *= mask
        
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(seq_normalized, seq)
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze()
        supervised_output = self.s_fc(state_hidden)

        actions = self.item_embeddings(logged_actions)
        rtg = self.return_embeddings(torch.arange(self.state_size).to(self.device))
        rtg = rtg.unsqueeze(0).repeat(states.shape[0], 1, 1).to(self.device)
        timesteps = torch.arange(self.state_size).to(self.device)
        attention_mask = mask.squeeze()
        
        _, action_preds, _ = self.DT.forward(
            seq, actions, acc_rewards, nov_rewards, div_rewards, rtg, timesteps, attention_mask=attention_mask,
        )

        last_preds = []
        for i in range(action_preds.shape[0]):
            last_preds.append(action_preds[i, len_states[i] - 1])
        last_preds = torch.stack(last_preds, dim=0)

        return supervised_output, last_preds


def main():
    parser = argparse.ArgumentParser(description='MODT4R: Multi-Objective Decision Transformer for Recommendations')
    
    parser.add_argument('--dataset', type=str, default='retail_rocket', choices=['retail_rocket', 'rc15'],
                        help='Dataset name')
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to data directory')
    parser.add_argument('--models_path', type=str, default=None,
                        help='Path to save models')
    
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Training batch size')
    parser.add_argument('--eval_iter', type=int, default=None,
                        help='Evaluation interval')
    
    parser.add_argument('--hidden_factor', type=int, default=64,
                        help='Hidden dimension size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate')
    parser.add_argument('--dropout_rate', type=float, default=0.1,
                        help='Dropout rate')
    
    parser.add_argument('--embed_dim', type=int, default=128,
                        help='Embedding dimension')
    parser.add_argument('--n_layer', type=int, default=1,
                        help='Number of transformer layers')
    parser.add_argument('--n_head', type=int, default=1,
                        help='Number of attention heads')
    parser.add_argument('--activation_function', type=str, default='relu',
                        help='Activation function')
    parser.add_argument('--dropout', type=float, default=0.1,
                        help='Transformer dropout')
    
    parser.add_argument('--loss_type', type=str, default='preds', 
                        choices=['act_preds', 'rew_preds', 'preds'],
                        help='Loss computation type')

    args = parser.parse_args()
    
    variant = vars(args)
    
    device = set_device()
    print(f'Using {torch.cuda.get_device_name(0)} for Training')
    print(f'Dataset: {args.dataset}')
    print(f'Epochs: {args.epochs}, Batch Size: {args.batch_size}, LR: {args.lr}')
    
    state_size, item_num = get_stats(args.data_path)
    train_loader = prepare_dataloader_mulrewards(args.data_path, args.batch_size, item_num=item_num)
    
    model = MODT(
        hidden_size=args.hidden_factor,
        item_num=item_num,
        state_size=state_size,
        dropout=args.dropout_rate,
        device=device,
        variant=variant,
    )
    
    criterion = nn.CrossEntropyLoss()
    criterion_rewards = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.to(device)
    
    epoch_times = []
    total_step = 0
    total_loss = 0
    
    print('Starting training...')
    for epoch in range(args.epochs):
        model.train()
        start_time = time.time()
        
        for state, len_state, action, next_state, len_next_state, is_buy, is_done, acc_rewards, nov_rewards, div_rewards in train_loader:
            model.zero_grad()
            
            supervised_output, action_preds, action_target, reward_preds, reward_target = model(
                state.to(device).long(),
                len_state.to(device).long(),
                next_state.to(device),
                acc_rewards.to(device),
                nov_rewards.to(device),
                div_rewards.to(device)
            )
            
            if args.loss_type == 'act_preds':
                loss = criterion(action_preds, action_target)
            elif args.loss_type == 'rew_preds':
                loss_action = criterion(action_preds, action_target) + criterion(supervised_output, action.to(device).long())
                loss_reward = criterion_rewards(reward_preds, reward_target)
                loss = loss_action + loss_reward
            else:
                loss_supervised = criterion(supervised_output, action.to(device).long())
                loss_dt = criterion(action_preds, action_target)
                loss = loss_supervised + loss_dt
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.25)
            optimizer.step()
            
            total_step += 1
            total_loss += loss.item()
            
            if total_step == 500:
                print(f'For 500 steps, {time.time() - start_time:.2f} seconds elapsed.')
            
            if total_step % 500 == 0:
                avg_loss = total_loss / total_step
                print(f'Epoch {epoch}  Step: {total_step}  Loss: {loss.item():.4f}  Avg Loss: {avg_loss:.4f}')
            
            if total_step % args.eval_iter == 0:
                save_path = f'{args.models_path}modt4r_{total_step}iter.pth'
                torch.save(model.state_dict(), save_path)
                print(f'Model saved: {save_path}')
        
        current_time = time.time()
        epoch_time = current_time - start_time
        epoch_times.append(epoch_time)
        print(f'Epoch {epoch+1}/{args.epochs} Done - Time: {epoch_time:.2f}s')
    
    total_training_time = sum(epoch_times)
    print(f'Total Training Time: {total_training_time:.2f} seconds')


if __name__ == '__main__':
    main()
