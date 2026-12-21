import os
import argparse
import torch
import numpy as np
from load_data2 import DataLoader2
from base_model import BaseModel
from semantic import SemanticExpert, settings, train as train_semantic, validation_mrr, vocabulary_id

parser = argparse.ArgumentParser(description="Parser for MoKGR")
parser.add_argument('--data_path', type=str, default='data/family/')
parser.add_argument('--tau', type=float, default=1.0)
parser.add_argument('--seed', type=int, default=1234)
parser.add_argument('--gpu', type=int, default=0)
parser.add_argument('--message', choices=['add', 'mul', 'query'], default='add')
parser.add_argument('--hidden_dim', type=int)
parser.add_argument('--lr', type=float)
parser.add_argument('--attn_dim', type=int)
parser.add_argument('--dropout', type=float)
parser.add_argument('--batch_size', type=int)
parser.add_argument('--eval_batch_size', type=int)
parser.add_argument('--eval_every', type=int, default=1)
parser.add_argument('--patience', type=int, default=20)
parser.add_argument('--checkpoint', type=str)
parser.add_argument('--semantic_checkpoint', type=str, nargs='+')
parser.add_argument('--semantic_weight', type=float)
parser.add_argument('--fit_semantic', action=argparse.BooleanOptionalAction, default=None)
parser.add_argument('--checkpoint_messages', action=argparse.BooleanOptionalAction, default=False)
evaluation = parser.add_mutually_exclusive_group()
evaluation.add_argument('--init_checkpoint', type=str)
evaluation.add_argument('--test', action='store_true')
evaluation.add_argument('--validate', action='store_true')
parser.add_argument('--epoch', type=int, default=300)
parser.add_argument('--fact_ratio', type=float, default=0.90)
parser.add_argument('--remove_1hop_edges', action='store_true')
# gate
parser.add_argument('--gate_threshold', type=float, default=0.1, help='the less the value, the more the layers to be continued')
parser.add_argument('--filter_known', action=argparse.BooleanOptionalAction, default=False)
parser.add_argument('--relation_context', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--active_gate', action='store_true')
# PPR
parser.add_argument('--sampling_percentage', type=float, default=1, help='The proportion of sub-images retained by PPR')
parser.add_argument('--PPR_alpha',type=float, default=0.85)
parser.add_argument('--max_iter', type=int, default=100)
parser.add_argument('--active_PPR', action="store_true")
# moe for hops
parser.add_argument('--num_experts', type=int, default=3)
parser.add_argument('--min_hop',type=int, default=3)
parser.add_argument('--max_hop',type=int, default=8)
parser.add_argument('--lambda_importance', type=float, default=1e-3, help= 'Importance loss weight')
parser.add_argument('--lambda_load', type=float, default=1e-4, help= 'Load balancing loss weight')
parser.add_argument('--lambda_noise', type=float, default=1)
parser.add_argument('--hop_temperature', type=float, default=1.1, help='temperature of Softmax, The smaller the value, the sharper the distribution.')
# moe for pruning
parser.add_argument('--pruning_temperature', type=float, default=1.5, help='temperature of Softmax, The smaller the value, the sharper the distribution.')
parser.add_argument('--K_source', type=int, default=1000)
parser.add_argument('--K_min', type=int, default=1000)
parser.add_argument('--K_max', type=int, default=2000)
parser.add_argument('--l_inflection', type=int, default=3, help='Define at which layer the peak value of 𝐾 is reached')
parser.add_argument('--a', type=float, default=3.0)
parser.add_argument('--num_pruning_experts', type=int, default=2)
parser.add_argument('--lambda_importance_pruning', type=float, default=1e-3)
parser.add_argument('--log_file', type=str, default='train.log', help='Log file name')
parser.add_argument('--cache_file', type=str)
parser.add_argument('--lambda_noise_pruning', type=float, default=1.0)

if __name__ == '__main__':
    dataset = os.path.basename(os.path.normpath(parser.parse_known_args()[0].data_path))
    if dataset == 'umls':
        parser.set_defaults(min_hop=1, max_hop=4, num_experts=3, batch_size=32,
                            eval_batch_size=128, attn_dim=32, lr=0.002, dropout=0.035,
                            lambda_noise=0.2, epoch=260, eval_every=5, patience=0,
                            K_min=135, K_max=135, K_source=135,
                            filter_known=True, relation_context=False)
    elif dataset == 'family':
        parser.set_defaults(min_hop=1, max_hop=4, num_experts=3, batch_size=64,
                            eval_batch_size=128, hidden_dim=64, attn_dim=24, lr=0.003,
                            dropout=0.12, message='mul', hop_temperature=0.8,
                            lambda_noise=0.2, epoch=72, eval_every=2, patience=9, filter_known=True,
                            K_min=3007, K_max=3007, K_source=3007, fact_ratio=0.8)
    elif dataset == 'WN18RR':
        parser.set_defaults(min_hop=1, max_hop=7, num_experts=5, batch_size=120,
                            eval_batch_size=128, attn_dim=12, lambda_noise=0.25,
                            lambda_noise_pruning=0.35, eval_every=3, filter_known=True,
                            K_source=48, K_min=32, K_max=90)
    elif dataset == 'nell':
        parser.set_defaults(min_hop=1, max_hop=5, num_experts=4, batch_size=96,
                            eval_batch_size=64, attn_dim=8, lr=0.002, lambda_noise=0.3,
                            K_source=20, K_min=16, K_max=36, eval_every=2, fact_ratio=0.75)
    elif dataset == 'fb15k-237':
        parser.set_defaults(min_hop=1, max_hop=4, num_experts=3, batch_size=72,
                            eval_batch_size=80, attn_dim=12, lr=0.002, lambda_noise=0.3,
                            K_source=18, K_min=12, K_max=28, eval_every=2)
    elif dataset == 'YAGO':
        parser.set_defaults(min_hop=1, max_hop=4, num_experts=3, batch_size=8,
                            eval_batch_size=16, attn_dim=8, lambda_noise=0.3, checkpoint_messages=True,
                            K_source=12, K_min=8, K_max=16, filter_known=True)
    args = parser.parse_args()
    evaluating = args.test or args.validate
    if args.fit_semantic is None:
        args.fit_semantic = dataset != 'family' and not (evaluating or args.semantic_checkpoint)
    if args.fit_semantic and (evaluating or args.semantic_checkpoint):
        parser.error('Fit a new semantic expert during graph training or load an existing one')
    if args.semantic_weight is not None and (not args.semantic_checkpoint or not 0 <= args.semantic_weight <= 1):
        parser.error('Semantic weight requires a semantic checkpoint and a value in [0, 1]')
    args.n_layer = args.max_hop

    opts = argparse.Namespace(**vars(args))

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)

    opts.perf_file = os.path.join(results_dir,  dataset + '_perf.txt')

    torch.cuda.set_device(opts.gpu)
    print('==> gpu:', opts.gpu)
    checkpoint = args.checkpoint or os.path.join(results_dir, dataset + "_best.pt")
    opts.vocabulary = vocabulary_id(args.data_path)
    restore_config = evaluating or (args.init_checkpoint and args.epoch == 0)
    if evaluating or args.init_checkpoint:
        state = torch.load(checkpoint if evaluating else args.init_checkpoint, map_location='cpu', weights_only=True)
        saved = state['config']
        if saved.get('vocabulary', opts.vocabulary) != opts.vocabulary:
            parser.error('Checkpoint and dataset vocabularies differ')
    if restore_config:
        for name in ('active_PPR', 'sampling_percentage', 'PPR_alpha', 'max_iter', 'fact_ratio'):
            setattr(opts, name, saved[name])
    if not (0 < opts.fact_ratio < 1 and 0 < opts.sampling_percentage <= 1
            and 0 <= opts.PPR_alpha < 1 and opts.max_iter > 0):
        parser.error("Invalid graph sampling settings")
    loader = DataLoader2(opts)
    opts.n_ent = loader.n_ent
    opts.n_rel = loader.n_rel

    if dataset == 'family':
        opts.lr = 0.0036
        opts.decay_rate = 0.999
        opts.lamb = 0.000017
        opts.hidden_dim = 48
        opts.attn_dim = 5
        #opts.n_layer = 3
        opts.n_layer = args.n_layer
        opts.dropout = 0.29
        opts.act = 'relu'
        opts.n_batch = 20
        opts.n_tbatch = 20
    elif dataset == 'umls':
        opts.lr = 0.0012
        opts.decay_rate = 0.998
        opts.lamb = 0.00014
        opts.hidden_dim = 64
        opts.attn_dim = 5
        #opts.n_layer = 5
        opts.n_layer = args.n_layer
        opts.dropout = 0.01
        opts.act = 'tanh'
        opts.n_batch = 10
        opts.n_tbatch = 10
    elif dataset == 'WN18RR':
        opts.lr = 0.0030
        opts.decay_rate = 0.994
        opts.lamb = 0.00014
        opts.hidden_dim = 64
        opts.attn_dim = 5
        #opts.n_layer = 5
        opts.n_layer = args.n_layer
        opts.dropout = 0.02
        opts.act = 'idd'
        opts.n_batch = 50
        opts.n_tbatch = 50
    elif dataset == 'fb15k-237':
        opts.lr = 0.0009
        opts.decay_rate = 0.9938
        opts.lamb = 0.000080
        opts.hidden_dim = 48
        opts.attn_dim = 5
        #opts.n_layer = 4
        opts.n_layer = args.n_layer
        opts.dropout = 0.0391
        opts.act = 'relu'
        opts.n_batch = 10
        opts.n_tbatch = 10
    elif dataset == 'nell':
        opts.lr = 0.0011
        opts.decay_rate = 0.9938
        opts.lamb = 0.000089
        opts.hidden_dim = 48
        opts.attn_dim = 5
        #opts.n_layer = 5
        opts.n_layer = args.n_layer
        opts.dropout = 0.2593
        opts.act = 'relu'
        opts.n_batch = 10
        opts.n_tbatch = 10
    elif dataset == 'YAGO':
        opts.lr = 0.001
        opts.decay_rate = 0.9429713470775948
        opts.lamb = 0.000946516892415447
        opts.hidden_dim = 64
        opts.attn_dim = 2
        #opts.n_layer = 8
        opts.n_layer = args.n_layer
        opts.dropout = 0.19456805575101324
        opts.act = 'relu'
        opts.n_batch = 5
        opts.n_tbatch = 5

    else:
        parser.error(f"Unknown dataset {dataset}")
    for name in ('lr', 'attn_dim', 'dropout', 'hidden_dim'):
        if getattr(args, name) is not None:
            setattr(opts, name, getattr(args, name))
    if args.batch_size is not None:
        opts.n_batch = args.batch_size
    if args.eval_batch_size is not None:
        opts.n_tbatch = args.eval_batch_size
    if min(opts.n_batch, opts.n_tbatch, opts.eval_every) < 1 or opts.epoch < 0:
        parser.error("Invalid batch size, validation interval or epoch count")
    if not opts.epoch and not (args.init_checkpoint and (args.fit_semantic or args.semantic_checkpoint)):
        parser.error('Zero epochs requires an initial graph checkpoint and a semantic expert')
    if evaluating or args.init_checkpoint:
        if (saved['n_ent'], saved['n_rel']) != (opts.n_ent, opts.n_rel):
            raise ValueError('Checkpoint and dataset do not match')
    if restore_config:
        opts = argparse.Namespace(**{**saved, 'perf_file': opts.perf_file, 'log_file': opts.log_file,
                                     'vocabulary': opts.vocabulary, 'data_path': args.data_path,
                                     'n_tbatch': args.eval_batch_size or saved['n_tbatch']})
    config_str = '%.4f, %.4f, %.6f,  %d, %d, %d, %d, %.4f,%s\n' % (opts.lr, opts.decay_rate, opts.lamb, opts.hidden_dim, opts.attn_dim, opts.n_layer, opts.n_batch, opts.dropout, opts.act)
    print(config_str)
    with open(opts.perf_file, 'a+') as f:
        f.write(config_str)

    model = BaseModel(opts, loader)

    if not evaluating:
        best_mrr = -1
        if args.init_checkpoint:
            if os.path.realpath(checkpoint) == os.path.realpath(args.init_checkpoint):
                parser.error('Choose a different output checkpoint for fine-tuning')
            model.model.load_state_dict(state['model'])
            if restore_config:
                model.current_epoch = state['epoch']
            best_mrr, _ = model.evaluate()
            torch.save(dict(model=model.model.state_dict(), epoch=model.current_epoch, mrr=float(best_mrr),
                            config=vars(opts)), checkpoint + '.tmp')
            os.replace(checkpoint + '.tmp', checkpoint)
            del state
        stale = 0
        for epoch in range(1, args.epoch + 1):
            loss = model.train_batch()
            print(f"Epoch {epoch} loss={loss:.6f}")
            if epoch % args.eval_every and epoch < args.epoch:
                continue
            mrr, out_str = model.evaluate()
            with open(opts.perf_file, 'a') as f:
                f.write(out_str)
            if mrr > best_mrr:
                best_mrr, stale = mrr, 0
                torch.save(dict(model=model.model.state_dict(), epoch=epoch, mrr=float(mrr),
                                config=vars(opts)), checkpoint + '.tmp')
                os.replace(checkpoint + '.tmp', checkpoint)
            else:
                stale += 1
                if args.patience > 0 and stale >= args.patience:
                    break
        if args.fit_semantic or args.semantic_checkpoint:
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model.model.load_state_dict(state['model'])
            model.current_epoch = state['epoch']
            if args.fit_semantic:
                configs = settings(dataset, args.gpu, args.seed)
                states = [train_semantic(cfg, loader) for cfg in configs]
                semantic = states[0] if len(states) == 1 else states
            else:
                semantic = SemanticExpert.read(args.semantic_checkpoint)
            model.semantic = SemanticExpert.from_state(semantic, loader)
            model.semantic_weight = args.semantic_weight
            if model.semantic_weight is None:
                model.semantic_weight = validation_mrr(model.semantic, loader, opts.n_tbatch, model.model)
            mrr, _ = model.evaluate()
            if mrr > best_mrr:
                best_mrr = mrr
                state.update(semantic=semantic, semantic_weight=model.semantic_weight, mrr=float(mrr))
                torch.save(state, checkpoint + '.tmp')
                os.replace(checkpoint + '.tmp', checkpoint)
        print(f'Best validation MRR {best_mrr:.6f}')
    else:
        model.model.load_state_dict(state['model'])
        model.current_epoch = state['epoch']
        if args.semantic_checkpoint:
            model.semantic = SemanticExpert.load(args.semantic_checkpoint, loader)
            model.semantic_weight = args.semantic_weight
            if model.semantic_weight is None:
                model.semantic_weight = validation_mrr(model.semantic, loader, opts.n_tbatch, model.model)
        elif 'semantic' in state:
            model.semantic = SemanticExpert.from_state(state['semantic'], loader)
            model.semantic_weight = state['semantic_weight']
            if torch.is_tensor(model.semantic_weight):
                model.semantic_weight = model.semantic_weight.cuda()
        _, out_str = model.evaluate('test' if args.test else 'valid')
        with open(opts.perf_file, 'a') as f:
            f.write(out_str)

    # Ensure cache is saved at the end
    if args.cache_file and loader.use_ppr and not loader.cache_hit:
        torch.save((loader.cache_key, loader.test_transition.cpu()), args.cache_file + '.tmp')
        os.replace(args.cache_file + '.tmp', args.cache_file)
