"""Command-line entry point for mLoRA continual learning."""

import os

for _thread_variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_thread_variable, '4')

import argparse
import json

from trainer import train

DEFAULTS = dict(
    model_name='mLoRA',
    device='0',
    adaptive_srank=1,
    tau_e=0.8,
    s_rank=None,
    RRS=None,
    use_muon=None,
    mlora_init_ridge=0.0,
    nesterov=False,
    ca=True,
    use_pc=False,
    eval_interval=1,
    exname='',
    train_samples_per_class=0,
    test_samples_per_class=0,
)


def load_json(settings_path):
    with open(settings_path) as f:
        return json.load(f)


def parse_unknown_args(unknown):
    """
    把 ['--lr','0.01','--rank','64'] 转成 dict
    """
    res = {}
    i = 0
    while i < len(unknown):
        if unknown[i].startswith("--"):
            key = unknown[i][2:]

            if i + 1 < len(unknown) and not unknown[i + 1].startswith("--"):
                value = unknown[i + 1]
                i += 2
            else:
                value = True
                i += 1

            # 类型自动转换
            res[key] = smart_convert(value)
        else:
            i += 1
    return res


def smart_convert(v):
    """自动类型转换"""
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        # int
        if v.isdigit():
            return int(v)
        # float
        try:
            return float(v)
        except:
            pass
        # bool string
        if v.lower() in ["true", "false"]:
            return v.lower() == "true"
    return v


def str2bool(v):
    if isinstance(v, bool):
        return v
    if str(v).lower() in ('true', '1', 'yes', 'on'):
        return True
    if str(v).lower() in ('false', '0', 'no', 'off'):
        return False
    raise argparse.ArgumentTypeError('Expected true/false or 1/0')


def setup_parser():
    parser = argparse.ArgumentParser(description='mLoRA continual learning')
    parser.add_argument(
        '--config', default='exps/mlora/cifar100.json', help='JSON experiment configuration.'
    )
    parser.add_argument(
        '--device', default=argparse.SUPPRESS, help='GPU IDs such as 0 or 0,1; use cpu for CPU.'
    )
    parser.add_argument(
        '--optim', choices=('sgd', 'adam', 'muon', 'muonp'), default=argparse.SUPPRESS
    )
    for name in ('RRS', 'use_muon', 'use_gao', 'ca', 'nesterov'):
        parser.add_argument(
            '--' + name, type=str2bool, nargs='?', const=True, default=argparse.SUPPRESS
        )
    parser.add_argument('--mlora_p_init', default=argparse.SUPPRESS)
    parser.add_argument('--mlora_basis', choices=('whitened', 'mapped'), default=argparse.SUPPRESS)
    parser.add_argument('--mlora_init_ridge', type=float, default=argparse.SUPPRESS)
    parser.add_argument('--eval_interval', type=int, default=argparse.SUPPRESS)
    return parser


def resolve_args(argv=None):
    parser = setup_parser()
    namespace, unknown = parser.parse_known_args(argv)
    args = {**DEFAULTS, **load_json(namespace.config), **vars(namespace)}
    args.update(parse_unknown_args(unknown))
    if str(args['model_name']).lower() != 'mlora':
        parser.error('This release supports model_name=mLoRA.')
    if args.get('use_muon') is not None:
        args['use_muon'] = str2bool(args['use_muon'])
        if args['use_muon'] and args.get('optim') != 'muonp':
            args['optim'] = 'muon'
        elif not args['use_muon'] and args.get('optim') in ('muon', 'muonp'):
            args['optim'] = 'sgd'
    else:
        args['use_muon'] = args.get('optim') in ('muon', 'muonp')
    args['RRS'] = True if args.get('RRS') is None else str2bool(args['RRS'])
    if args.get('exname') is None:
        args['exname'] = ''
    return args


def main(argv=None):
    train(resolve_args(argv))


if __name__ == '__main__':
    main()
