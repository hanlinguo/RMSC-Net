import torch
import torch.optim as optim
from tqdm import trange
import os
from logger import Logger
from test import valid
from loss import MatchLoss
from utils import tocuda
from tensorboardX import SummaryWriter
from warmupMultiStepLR import WarmupMultiStepLR


def train_step(step, optimizer, model, match_loss, data, scheduler):
    model.train()


    res_logits, res_e_hat = model(data)
    loss = 0
    loss_val = []
    for i in range(len(res_logits)):
        loss_i, geo_loss, cla_loss, l2_loss, _, _ = match_loss.run(step, data, res_logits[i], res_e_hat[i])
        loss += loss_i
        loss_val += [geo_loss, cla_loss, l2_loss]
    optimizer.zero_grad()
    loss.backward()

    optimizer.step()

    if scheduler is not None:
        scheduler.step()

    return loss_val, loss.detach()


def train(model, train_loader, valid_loader, config):
    model.cuda()
    optimizer = optim.Adam(model.parameters(), lr=config.train_lr, weight_decay = config.weight_decay)
    scheduler = WarmupMultiStepLR(optimizer, [200000, 400000, 450000], warmup_iters=100000,
                                  warmup_factor=0.01, warmup_method='linear')
    match_loss = MatchLoss(config)

    checkpoint_path = os.path.join(config.log_path, 'checkpoint.pth')
    config.resume = os.path.isfile(checkpoint_path)
    writer = SummaryWriter(os.path.join(config.log_base, "events"))
    if config.resume:
        print('==> Resuming from checkpoint..')
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        best_acc = checkpoint['best_acc']
        start_epoch = checkpoint['epoch']
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint["optimizer"])
        # Restore scheduler progress using the configured milestones.
        if checkpoint.get('scheduler') is not None:
            scheduler.load_state_dict(dict(checkpoint['scheduler'], milestones=scheduler.milestones))
        else:
            scheduler.last_epoch = start_epoch
            scheduler.base_lrs = [g.get('initial_lr', config.train_lr) for g in optimizer.param_groups]
        for group, lr in zip(optimizer.param_groups, scheduler.get_lr()):
            group['lr'] = lr
        logger_train = Logger(os.path.join(config.log_path, 'log_train.txt'), title="RMSC-Net", resume=True)
        logger_valid = Logger(os.path.join(config.log_path, 'log_valid.txt'), title="RMSC-Net", resume=True)
    else:
        best_acc = -1
        start_epoch = 0
        logger_train = Logger(os.path.join(config.log_path, 'log_train.txt'), title="RMSC-Net")
        logger_train.set_names(['Learning Rate'] + ['Geo Loss', 'Classif Loss', 'L2 Loss']*(model.iter_num + 2))
        logger_valid = Logger(os.path.join(config.log_path, 'log_valid.txt'), title="RMSC-Net")
        logger_valid.set_names(['Valid Acc'] + ['Geo Loss', 'Classif Loss', 'L2 Loss'])
    train_loader_iter = iter(train_loader)
    for step in trange(start_epoch, config.train_iter, ncols=config.tqdm_width):
        try:
            train_data = next(train_loader_iter)
        except StopIteration:
            train_loader_iter = iter(train_loader)
            train_data = next(train_loader_iter)
        train_data = tocuda(train_data)

        # run training
        cur_lr = optimizer.param_groups[0]['lr']
        loss_vals, loss = train_step(step, optimizer, model, match_loss, train_data, scheduler)

        writer.add_scalar('Train-Learn Rate', cur_lr, step)
        writer.add_scalar('Train-TotalLoss', loss, step)
        writer.add_scalar('Train-RegressionLoss_Geo_Loss_', loss_vals[0], step)
        writer.add_scalar('Train-ClassifyLoss', loss_vals[1], step)
        writer.add_scalar('Train-L2 Loss', loss_vals[2], step)


        logger_train.append([cur_lr] + loss_vals)

        # Check if we want to write validation
        cur_step = step + 1
        b_save = (cur_step % config.save_intv) == 0
        b_validate = (cur_step % config.val_intv) == 0

        if b_validate:
            va_res, geo_loss, cla_loss, l2_loss,  precision, _, _  = valid(valid_loader, model, step, config)

            writer.add_scalar('Val_mAP', va_res, step)
            writer.add_scalar('Val_GeoLoss', geo_loss, step)
            writer.add_scalar('Val_ClaLoss', cla_loss, step)
            writer.add_scalar('Val_L2Loss', l2_loss, step)

            logger_valid.append([va_res, geo_loss, cla_loss, l2_loss])
            if va_res> best_acc:
                print("Saving best model with va_res = {}, geo_loss = {}, cla_loss = {}, l2_loss = {},  precision = {}".format(va_res, geo_loss, cla_loss, l2_loss,  precision))
                best_acc = va_res
                torch.save({
                'epoch': step + 1,
                'state_dict': model.state_dict(),
                'best_acc': best_acc,
                'optimizer' : optimizer.state_dict(),
                'scheduler': scheduler.state_dict() if scheduler is not None else None,
                }, os.path.join(config.log_path, 'model_best.pth'))

        if b_save:
            torch.save({
            'epoch': step + 1,
            'state_dict': model.state_dict(),
            'best_acc': best_acc,
            'optimizer' : optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            }, checkpoint_path)
