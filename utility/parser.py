import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Argument Parser for the MM-Rec Model")

    general_group = parser.add_argument_group('Data & General Settings')
    general_group.add_argument('--data_path', type=str, default='./data/', 
                               help='Input data path.')
    general_group.add_argument('--dataset', type=str, default='yelp', 
                               help='Choose a dataset from {yelp, netflix, etc.}')
    general_group.add_argument('--seed', type=int, default=2022, 
                               help='Random seed for reproducibility.')
    general_group.add_argument('--gpu_id', type=int, default=0, 
                               help='GPU ID to use. -1 for CPU.')
    general_group.add_argument('--verbose', type=int, default=1, 
                               help='Interval of evaluation.')
    general_group.add_argument('--Ks', type=str, default='[10, 20, 40]', 
                               help='K values for Recall@K and NDCG@K evaluation.')
    general_group.add_argument('--test_flag', nargs='?', default='part', help='Specify the test type from {part, full}')

    training_group = parser.add_argument_group('Training Hyperparameters')
    training_group.add_argument('--epoch', type=int, default=1000, 
                                help='Number of training epochs.')
    training_group.add_argument('--batch_size', type=int, default=2048, 
                                help='Batch size for training.')
    training_group.add_argument('--lr', type=float, default=0.001, 
                                help='Learning rate.')
    training_group.add_argument('--early_stopping_patience', type=int, default=10, 
                                help='Number of epochs with no improvement to trigger early stopping.')
    training_group.add_argument('--embed_size', type=int, default=64, 
                                help='Dimensionality of user and item embeddings.')
    training_group.add_argument('--drop_rate', type=float, default=0.1, 
                                help='Dropout rate for node features.')

    llm_gnn_group = parser.add_argument_group('LLM-GNN Channel')
    llm_gnn_group.add_argument('--layers', type=int, default=3, 
                               help='Number of GNN layers for the LLM-GNN channel.')
    llm_gnn_group.add_argument('--gumbel_tau', type=float, default=0.2, 
                               help='Temperature for Gumbel-Softmax in LLM-GNN.')

    ta_gnn_group = parser.add_argument_group('TA-GNN Channel')
    ta_gnn_group.add_argument('--enable_TA_GNN', action='store_true', 
                              help='If specified, enables the Temporal-Aware GNN module.')
    ta_gnn_group.add_argument('--num_subgraphs', type=int, default=10, 
                              help='Number of temporal subgraphs (T). Must match your preprocessed data!')
    ta_gnn_group.add_argument('--temporal_gnn_layers', type=int, default=2, 
                              help='Number of GNN layers within each temporal subgraph.')
    ta_gnn_group.add_argument('--gru_layers', type=int, default=2, 
                              help='Number of layers in the GRU for sequence modeling.')
    ta_gnn_group.add_argument('--num_attention_heads', type=int, default=4, 
                              help='Number of heads in the multi-head self-attention layer.')
    ta_gnn_group.add_argument('--leaky', type=float, default=0.1, 
                              help='Negative slope for the LeakyReLU activation.')

    loss_group = parser.add_argument_group('Loss & Regularization')
    loss_group.add_argument('--l2_reg', type=float, default=1e-5, 
                            help='Weight for L2 regularization on embeddings (L_param).')
    loss_group.add_argument('--ssl_reg', type=float, default=0.2, 
                            help='Weight for the InfoNCE SSL contrastive loss.')
    loss_group.add_argument('--ssl_temp', type=float, default=0.1, 
                            help='Temperature parameter (τ) for the InfoNCE SSL loss.')
    loss_group.add_argument('--feat_reg', type=float, default=0.7, 
                            help='Weight for Feature Alignment Loss (L_feat).')
    loss_group.add_argument('--pred_reg', type=float, default=0.1, 
                            help='Weight for Prediction Alignment Loss (L_pred).')
    loss_group.add_argument('--unique_reg', type=float, default=1e-6, 
                            help='Weight for Channel Uniqueness Loss (L_unique).')
    loss_group.add_argument('--pred_temp', type=float, default=0.5, 
                            help='Temperature for prediction alignment KL divergence.')

    return parser.parse_args()