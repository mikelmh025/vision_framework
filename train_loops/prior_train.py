import numpy as np
import torch
import os
from torch.utils.tensorboard import SummaryWriter

def prior_train_control(train_package):
    config = train_package['config']

    train_summary_writer = SummaryWriter(os.path.join(config['general']['save_root'], 'summaries/train'))
    eval_summary_writer = SummaryWriter(os.path.join(config['general']['save_root'], 'summaries/eval'))
    fp_log_res = open(os.path.join(config['general']['save_root'], 'results_log.txt'), 'w')

    train_package['summary_writers'] = {'train':train_summary_writer, 'eval':eval_summary_writer, 'fp_log_res':fp_log_res}

    if train_package['config']['train']['loop_type'] == 'drops':
        return prior_drops(train_package)
    else:
        return 

def prior_drops(train_package):
    config = train_package['config']
    imbalance_info = train_package['imbalance_info']

    options = config['train']['drops']
    counts = np.asarray(imbalance_info['samples_per_cls'], dtype=float)
    if np.any(counts <= 0):
        raise ValueError("DROPS requires a training example in each class.")
    if options['re_weight_type'] == 'none' or options['is_upsampling']:
        # Equal class weights without assuming a particular dataset size.
        counts[:] = counts.max()
    elif options['re_weight_type'] == 'sqrt':
        counts = np.sqrt(counts)
    imbalance_info['samples_per_cls'] = counts.tolist()

    if options['metric_base'] == 'uniform':
        base = np.ones_like(counts)
    elif options['metric_base'] == 'prior':
        base = 1.0 / counts
    elif options['metric_base'] == 'recip_prior':
        base = counts
    else:
        raise ValueError(f"Unknown DROPS metric base {options['metric_base']!r}.")
    g_y = torch.tensor(base / base.sum(), dtype=torch.float32)
    alpha_y = torch.tensor(counts.sum() / counts, dtype=torch.float32)
    r_list = g_y.clone()
    lambd = 1.0

    train_package['drops_info'] = {
        'g_y': g_y,
        'alpha_y': alpha_y,
        'lambd': lambd,
        'r_list': r_list,
    }
    # 'delta': config['train']['drops']['eps']

    return train_package


def post_train(train_package):
    train_summary_writer, eval_summary_writer, fp_log_res = \
        train_package['summary_writers']['train'], train_package['summary_writers']['eval'], train_package['summary_writers']['fp_log_res']
    
    fp_log_res.close()
    train_summary_writer.close()
    eval_summary_writer.close()

