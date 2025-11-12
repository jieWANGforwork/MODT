import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3'
import torch
import numpy as np
import argparse
import pandas as pd
import setproctitle

from src.utils import *
from src.evaluate_mo import evaluate_m3
from MODT4R import MODT

setproctitle.setproctitle('MODT4R')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MODT4R Testing')
    
    # Dataset and paths
    parser.add_argument('--dataset', type=str, default='retail_rocket', 
                        choices=['retail_rocket', 'rc15', 'lfm'],
                        help='Dataset name')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to data directory')
    parser.add_argument('--models_path', type=str, required=True,
                        help='Path to load models from')
    
    # Model parameters
    parser.add_argument('--hidden_factor', type=int, default=64,
                        help='Hidden dimension size')
    parser.add_argument('--dropout_rate', type=float, default=0.1,
                        help='Dropout rate')
    
    # Transformer parameters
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
    
    # Evaluation parameters
    parser.add_argument('--eval_iter', type=int, default=10000,
                        help='Evaluation interval (model checkpoint steps)')
    parser.add_argument('--start_step', type=int, default=1,
                        help='Start evaluation from step (multiplied by eval_iter)')
    parser.add_argument('--end_step', type=int, default=2,
                        help='End evaluation at step (multiplied by eval_iter)')
    parser.add_argument('--avg_sim', type=float, default=0.228,
                        help='Average similarity threshold for diversity calculation')
    parser.add_argument('--epsilon', type=float, default=0.2,
                        help='Novelty threshold for determining if predicted item is novel')
    
    args = parser.parse_args()
    
    # Load diversity embedding matrix
    args.div_emb_matrix = torch.load(f'{args.models_path}gru_embedding.pt')
    args.div_emb_matrix.weight.requires_grad = False
    
    variant = vars(args)

    device = set_device()
    print('Using {} For Testing'.format(torch.cuda.get_device_name(0)))
    print(f'Dataset: {args.dataset}')

    state_size, item_num = get_stats(args.data_path)
    
    model = MODT(
        hidden_size=args.hidden_factor,
        item_num=item_num,
        state_size=state_size,
        dropout=args.dropout_rate,
        device=device,
        variant=variant,
    )

    model.eval()
    model.to(device)

    # Load test data
    print('Loading test data...')
    eval_sessions = pd.read_pickle(args.data_path + 'sampled_test.df')
    print(f'Test sessions: {len(eval_sessions)}')
    
    # Load embeddings similarity matrix for diversity calculation
    embds_sim = np.load(f'{args.models_path}embs_sims.npy', allow_pickle=True)
    print(f'Average similarity: {args.avg_sim}')
    
    # Test model at different checkpoints
    print('\nStarting evaluation...')
    print(f'Evaluating from step {args.start_step * args.eval_iter} to {args.end_step * args.eval_iter}')
    
    for total_step in range(args.eval_iter * args.start_step, args.eval_iter * args.end_step, args.eval_iter):
        model_path = args.models_path + 'modt4r_{}iter.pth'.format(total_step)
        print(f'\nEvaluating checkpoint: {model_path}')
        
        try:
            ckpt = torch.load(model_path)
            model.load_state_dict(ckpt)
            
            val_metrics = evaluate_m3(
                model, args, 'test', state_size, item_num, device, 
                args.div_emb_matrix, eval_sessions=eval_sessions,
                embds_sim=embds_sim, avg_sim=args.avg_sim, epsilon=args.epsilon
            )
            
            print(f'Step {total_step} - Metrics: {val_metrics}')
        except FileNotFoundError:
            print(f'Model file not found: {model_path}')
        except Exception as e:
            print(f'Error loading/evaluating model: {e}')
    
    print('\nEvaluation complete!')





