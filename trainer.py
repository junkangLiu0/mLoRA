import os
import re
import os.path
import sys
import logging
import copy
import time
import json
from decimal import Decimal
import torch
import numpy as np
from utils import factory
from utils.data_manager import DataManager
from utils.evaluation_schedule import should_evaluate_task
from utils.toolkit import count_parameters


def early_stop_deficit(accuracy, reference, margin):
    """Compare percentage points exactly at the reported decimal precision."""
    return Decimal(str(reference)) - Decimal(str(accuracy)) > Decimal(str(margin))


def train(args):
    defaults = dict(
        device='0',
        ca=True,
        prefix='',
        use_flat=False,
        rho=0.0,
        use_slora=False,
        use_plora=False,
        merge_gamma=0.0,
        slora_gamma=0.0,
        plora_gamma=0.0,
        lora_type='elora',
        use_pc=False,
        use_main_protect=True,
        main_protect_strength=0.05,
        use_gao=False,
        optim='sgd',
        use_visual_prototypes=None,
        prototype_alpha=0.2,
    )
    args = {**defaults, **args}
    # ======================================================
    # FIX 1: seed must be iterable-safe
    # ======================================================
    seed = args['seed']
    if isinstance(seed, int):
        seed_list = [seed]
    elif isinstance(seed, (list, tuple)):
        seed_list = seed
    else:
        seed_list = [int(seed)]

    # ======================================================
    # FIX 2: device parsing safe
    # ======================================================
    device = copy.deepcopy(args['device'])
    if isinstance(device, str):
        device = device.split(',')

    for s in seed_list:
        args_copy = copy.deepcopy(args)
        args_copy['seed'] = s
        args_copy['device'] = device
        _train(args_copy)


def _train(args):

    eval_interval = int(args.get('eval_interval', 1))
    if eval_interval < 1:
        raise ValueError('eval_interval must be >= 1')

    if args["ca"]:
        prefix_head = "ca"
    else:
        prefix_head = "standard_head"

    prefix_lora = args["prefix"]
    if prefix_lora != "":
        prefix_lora += "_"

    if args["use_flat"]:
        prefix_lora += "rho=" + str(args["rho"]) + "_"

    if not args["use_slora"] and not args["use_plora"]:
        prefix_lora += 'seq_lora'
    else:
        if args["use_slora"] and not args["use_plora"]:
            prefix_lora += "slora"
        elif not args["use_slora"] and args["use_plora"]:
            prefix_lora += "plora"
        else:
            prefix_lora += "slora+plora"

    prefix_lora += (
        "_mg="
        + str(args["merge_gamma"])
        + "_sg="
        + str(args["slora_gamma"])
        + "_pg="
        + str(args["plora_gamma"])
    )

    logdir = 'logs/{}/{}_tasks/{}/{}'.format(
        args['dataset'], args['total_sessions'], prefix_head, prefix_lora
    )

    args['logdir'] = logdir

    print(logdir)
    if not os.path.exists(logdir):
        os.makedirs(logdir)

    logfilename = os.path.join(
        logdir,
        '{}_slora{}_plora{}_rank{}_{}_{}_{}-{}'.format(
            args['seed'],
            args["use_slora"],
            args["use_plora"],
            args['rank'],
            args["lora_type"],
            args["model_name"],
            args["optim"],
            args["lrate"],
        ),
    )

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(filename)s] => %(message)s',
        handlers=[
            logging.FileHandler(filename=logfilename + '.txt'),
            logging.StreamHandler(sys.stdout),
        ],
    )

    print(logfilename)

    _set_random(args)
    _set_device(args)

    print_args(args)

    data_manager = DataManager(
        args['dataset'], args['shuffle'], args['seed'], args['init_cls'], args['increment'], args
    )

    model = factory.get_model(args['model_name'], args)

    cnn_curve, cnn_curve_with_task, nme_curve, cnn_curve_task = (
        {'top1': []},
        {'top1': []},
        {'top1': []},
        {'top1': []},
    )

    # record curves
    old_task_acc_curve = []
    new_task_acc_curve = []
    overall_acc_curve = []
    reference = args.get('early_stop_reference')
    if isinstance(reference, str):
        reference = [float(value) for value in reference.split(',') if value.strip()]
    if reference is not None and len(reference) < data_manager.nb_tasks:
        raise ValueError('early_stop_reference needs one accuracy per task')
    early_stop_margin = float(args.get('early_stop_margin', 1.0))
    early_stop_start_task = int(args.get('early_stop_start_task', (data_manager.nb_tasks + 1) // 2))
    stopped_early = False
    evaluated_tasks = []

    for task_id in range(data_manager.nb_tasks):

        time_start = time.time()
        model.incremental_train(data_manager)
        time_end = time.time()
        logging.info('Time:{}'.format(time_end - time_start))

        if not should_evaluate_task(task_id + 1, data_manager.nb_tasks, eval_interval):
            model.after_task()
            # Keep task indices aligned; unmeasured accuracies are not zero.
            for curve in (
                cnn_curve['top1'],
                cnn_curve_with_task['top1'],
                cnn_curve_task['top1'],
                old_task_acc_curve,
                new_task_acc_curve,
                overall_acc_curve,
            ):
                curve.append(float('nan'))
            model.acc_matrix[: task_id + 1, task_id] = np.nan
            logging.info(
                'Skipped task-end evaluation at task %d (eval_interval=%d)',
                task_id + 1,
                eval_interval,
            )
            continue

        time_start = time.time()
        cnn_accy, cnn_accy_with_task, nme_accy, cnn_accy_task = model.eval_task()
        time_end = time.time()
        logging.info('Time:{}'.format(time_end - time_start))

        model.after_task()
        evaluated_tasks.append(task_id + 1)

        cnn_curve['top1'].append(cnn_accy['top1'])
        cnn_curve_with_task['top1'].append(cnn_accy_with_task['top1'])
        cnn_curve_task['top1'].append(cnn_accy_task)

        # ======================================================
        # Record Old / New / Overall test accuracy
        # acc_matrix shape is usually [task_id, eval_session]
        # so use column task_id for current evaluation results
        # ======================================================
        cur_task_accs = model.acc_matrix[: task_id + 1, task_id]

        overall_acc = np.mean(cur_task_accs)

        if task_id == 0:
            old_task_acc = cur_task_accs[task_id]
        else:
            old_task_acc = np.mean(cur_task_accs[:task_id])

        new_task_acc = cur_task_accs[task_id]

        old_task_acc_curve.append(old_task_acc)
        new_task_acc_curve.append(new_task_acc)
        overall_acc_curve.append(overall_acc)

        logging.info('Old Tasks test acc: {}'.format(old_task_acc))
        logging.info('New Task test acc: {}'.format(new_task_acc))
        logging.info('Overall test Accuracy: {}'.format(overall_acc))

        logging.info('CNN top1 curve: {}'.format(cnn_curve['top1']))
        # logging.info('CNN top1 with task curve: {}'.format(cnn_curve_with_task['top1']))
        # logging.info('CNN top1 task curve: {}'.format(cnn_curve_task['top1']))

        if task_id > 0 and eval_interval == 1:
            diagonal = np.diag(model.acc_matrix)
            forgetting = np.mean(
                (np.max(model.acc_matrix, axis=1) - model.acc_matrix[:, task_id])[:task_id]
            )
            backward = np.mean((model.acc_matrix[:, task_id] - diagonal)[:task_id])

            logging.info("Forgetting: {:.4f}\tBackward: {:.4f}".format(forgetting, backward))

        # Compare the same task checkpoint to a completed reference run.
        # Task numbers in the configuration are one-based.
        if (
            reference is not None
            and task_id + 1 >= early_stop_start_task
            and early_stop_deficit(cnn_accy['top1'], reference[task_id], early_stop_margin)
        ):
            logging.info(
                'Early stop at task %d: top1 %.2f versus reference %.2f ' '(margin %.2f)',
                task_id,
                cnn_accy['top1'],
                reference[task_id],
                early_stop_margin,
            )
            marker = args.get('early_stop_marker')
            if marker:
                with open(marker, 'w') as handle:
                    json.dump(
                        dict(
                            task=task_id + 1,
                            accuracy=float(cnn_accy['top1']),
                            reference=float(reference[task_id]),
                            margin=early_stop_margin,
                        ),
                        handle,
                    )
            stopped_early = task_id + 1 < data_manager.nb_tasks
            break

    logging.info('Run outcome: %s', 'early_stopped' if stopped_early else 'complete')
    logging.info('Completed tasks: %d/%d', len(cnn_curve['top1']), data_manager.nb_tasks)
    logging.info('Accuracy Matrix:\n{}'.format(model.acc_matrix.T.round(2)))
    if eval_interval > 1:
        logging.info('Average Accuracy uses evaluated tasks only: %s', evaluated_tasks)
    logging.info('Average Accuracy: {}'.format(np.nanmean(cnn_curve['top1'])))
    logging.info('Last Accuracy: {}'.format(cnn_curve['top1'][-1]))

    # ======================================================
    # Save task-wise accuracy records as .npy
    # ======================================================
    acc_record = {
        'eval_interval': eval_interval,
        'evaluated_tasks': np.array(evaluated_tasks, dtype=int),
        'old_task_acc': np.array(old_task_acc_curve),
        'new_task_acc': np.array(new_task_acc_curve),
        'overall_acc': np.array(overall_acc_curve),
        'cnn_top1_curve': np.array(cnn_curve['top1']),
        'cnn_top1_with_task_curve': np.array(cnn_curve_with_task['top1']),
        'cnn_top1_task_curve': np.array(cnn_curve_task['top1'], dtype=object),
        'acc_matrix': model.acc_matrix.copy(),
    }

    plot_dir = 'plot'
    os.makedirs(plot_dir, exist_ok=True)

    date_str = time.strftime('%m%d_%H%M')

    # Replace characters that are invalid in Windows/Linux filenames.
    exname = args.get('exname')
    exname = '' if exname is None else str(exname).strip()
    safe_exname = re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', '_', exname).strip(' .')
    exname_suffix = f"_{safe_exname}" if safe_exname else ""

    npy_filename = (
        f"{args['model_name']}_{args['seed']}_{args['dataset']}"
        f"_total_sessions{args['total_sessions']}"
        f"_lr{args['lrate']}"
        f"_rank{args['rank']}"
        f"_optim{args['optim']}"
        f"_ca{args.get('ca', False)}"
        f"_use_gao{args.get('use_gao', False)}"
        f"_tau_e{args.get('tau_e', 'none')}"
        f"_adaptive_srank{args.get('adaptive_srank', False)}"
        f"_s_rank{args.get('s_rank', 'none')}"
        f"{exname_suffix}"
        f"_{date_str}.npy"
    )

    npy_path = os.path.join(plot_dir, npy_filename)
    np.save(npy_path, acc_record)

    logging.info('Saved accuracy record to: {}'.format(npy_path))


def _set_device(args):
    device_type = args['device']

    gpus = []

    if isinstance(device_type, str):
        device_type = device_type.split(',')
    elif not isinstance(device_type, (list, tuple)):
        device_type = [device_type]

    for d in device_type:
        if isinstance(d, torch.device):
            gpus.append(d)
            continue
        # Dynamic CLI parsing turns 0 into int and -1 into float. JSON may
        # also provide a scalar or a list of numeric device IDs.
        if isinstance(d, (float, np.floating)):
            if not np.isfinite(d) or d != int(d):
                raise ValueError('Device ID must be an integer, received {!r}'.format(d))
            d = int(d)
        d = str(d).strip()
        if d in ('-1', 'cpu'):
            gpus.append(torch.device('cpu'))
        elif d == 'cuda' or d.startswith('cuda:'):
            gpus.append(torch.device(d))
        else:
            gpus.append(torch.device(f'cuda:{d}'))

    args['device'] = gpus


def _set_random(args):
    torch.manual_seed(args['seed'])
    torch.cuda.manual_seed(args['seed'])
    torch.cuda.manual_seed_all(args['seed'])

    np.random.seed(args['seed'])

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def print_args(args):
    for key, value in args.items():
        logging.info('{}: {}'.format(key, value))
