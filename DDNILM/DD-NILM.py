# -*- coding: utf-8 -*-

import os
import random
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import data_provider
import model
from numpy import genfromtxt
from time import time

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"

def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--window_len',
                        type=int,
                        default=,
                        help='the length of the input window')
    parser.add_argument('--appliance_name',
                        type=str,
                        default='',
                        help='the name of the appliance')
    parser.add_argument('--data_dir',
                        type=str,
                        default='',
                        help='this is the directory of the training samples')
    parser.add_argument('--batch_size',
                        type=int,
                        default=,
                        help='The batch size of training examples')
    parser.add_argument('--n_epoch',
                        type=int,
                        default=,
                        help='The number of epoches.')
    parser.add_argument('--patience',
                        type=int,
                        default=)
    parser.add_argument('--seed',
                        type=int,
                        default=)
    return parser.parse_args()

args = get_arguments()
print(torch.cuda.is_available())

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

dev = 100
for i, name in enumerate(['ChipPress', 'ChipSaw', 'HighTemperatureOven', 'PickAndPlaceUnit', 'ScreenPrinter',
                        'SolderingOven', 'VacuumOven', 'VacuumPump1', 'VacuumPump2', 'WashingMachine']):
    if args.appliance_name == name:
        dev = i

def load_dataset():
    str1 = args.data_dir + 'ChipPress'
    str2 = args.data_dir + 'ChipSaw'
    str3 = args.data_dir + 'HighTemperatureOven'
    str4 = args.data_dir + 'PickAndPlaceUnit'
    str5 = args.data_dir + 'ScreenPrinter'
    str6 = args.data_dir + 'SolderingOven'
    str7 = args.data_dir + 'VacuumOven'
    str8 = args.data_dir + 'VacuumPump1'
    str9 = args.data_dir + 'VacuumPump2'
    str10 = args.data_dir + 'WashingMachine'

    train1 = genfromtxt(str1 + '_training_on.csv', delimiter=',')
    train2 = genfromtxt(str2 + '_training_on.csv', delimiter=',')
    train3 = genfromtxt(str3 + '_training_on.csv', delimiter=',')
    train4 = genfromtxt(str4 + '_training_on.csv', delimiter=',')
    train5 = genfromtxt(str5 + '_training_on.csv', delimiter=',')
    train6 = genfromtxt(str6 + '_training_on.csv', delimiter=',')
    train7 = genfromtxt(str7 + '_training_on.csv', delimiter=',')
    train8 = genfromtxt(str8 + '_training_on.csv', delimiter=',')
    train9 = genfromtxt(str9 + '_training_on.csv', delimiter=',')
    train10 = genfromtxt(str10 + '_training_on.csv', delimiter=',')

    val1 = genfromtxt(str1 + '_validation_on.csv', delimiter=',')
    val2 = genfromtxt(str2 + '_validation_on.csv', delimiter=',')
    val3 = genfromtxt(str3 + '_validation_on.csv', delimiter=',')
    val4 = genfromtxt(str4 + '_validation_on.csv', delimiter=',')
    val5 = genfromtxt(str5 + '_validation_on.csv', delimiter=',')
    val6 = genfromtxt(str6 + '_validation_on.csv', delimiter=',')
    val7 = genfromtxt(str7 + '_validation_on.csv', delimiter=',')
    val8 = genfromtxt(str8 + '_validation_on.csv', delimiter=',')
    val9 = genfromtxt(str9 + '_validation_on.csv', delimiter=',')
    val10 = genfromtxt(str10 + '_validation_on.csv', delimiter=',')

    test1 = genfromtxt(str1 + '_test_on.csv', delimiter=',')
    test2 = genfromtxt(str2 + '_test_on.csv', delimiter=',')
    test3 = genfromtxt(str3 + '_test_on.csv', delimiter=',')
    test4 = genfromtxt(str4 + '_test_on.csv', delimiter=',')
    test5 = genfromtxt(str5 + '_test_on.csv', delimiter=',')
    test6 = genfromtxt(str6 + '_test_on.csv', delimiter=',')
    test7 = genfromtxt(str7 + '_test_on.csv', delimiter=',')
    test8 = genfromtxt(str8 + '_test_on.csv', delimiter=',')
    test9 = genfromtxt(str9 + '_test_on.csv', delimiter=',')
    test10 = genfromtxt(str10 + '_test_on.csv', delimiter=',')

    tra_set_x = train4[:, 0]
    train_y = np.dstack((train1[:, 1], train2[:, 1], train3[:, 1], train4[:, 1], train5[:, 1], train6[:, 1],
                         train7[:, 1], train8[:, 1], train9[:, 1], train10[:, 1]))
    tra_set_y = train_y[0]
    train_s = np.dstack((train1[:, 2], train2[:, 2], train3[:, 2], train4[:, 2], train5[:, 2], train6[:, 2],
                         train7[:, 2], train8[:, 2], train9[:, 2], train10[:, 2]))
    tra_set_s = train_s[0]

    val_set_x = val4[:, 0]
    val_y = np.dstack((val1[:, 1], val2[:, 1], val3[:, 1], val4[:, 1], val5[:, 1], val6[:, 1], val7[:, 1], val8[:, 1],
                       val9[:, 1], val10[:, 1]))
    val_set_y = val_y[0]
    val_s = np.dstack((val1[:, 2], val2[:, 2], val3[:, 2], val4[:, 2], val5[:, 2], val6[:, 2], val7[:, 2], val8[:, 2],
                       val9[:, 2], val10[:, 2]))
    val_set_s = val_s[0]

    test_set_x = test4[:, 0]
    test_y = np.dstack((test1[:, 1], test2[:, 1], test3[:, 1], test4[:, 1], test5[:, 1], test6[:, 1], test7[:, 1],
                        test8[:, 1], test9[:, 1], test10[:, 1]))
    test_set_y = test_y[0]
    test_s = np.dstack((test1[:, 2], test2[:, 2], test3[:, 2], test4[:, 2], test5[:, 2], test6[:, 2], test7[:, 2],
                        test8[:, 2], test9[:, 2], test10[:, 2]))
    test_set_s = test_s[0]

    return tra_set_x, tra_set_y, tra_set_s, val_set_x, val_set_y, val_set_s, test_set_x, test_set_y, test_set_s

tra_set_x, tra_set_y, tra_set_s, val_set_x, val_set_y, val_set_s, test_set_x, test_set_y, test_set_s = load_dataset()

window_len = args.window_len
out_len = window_len
offset = int(0.5 * (window_len - 1.0))
devices_num = 10

tra_kwag = {
    'inputs': tra_set_x,
    'targets': tra_set_y,
    'targets_s': tra_set_s,
}
val_kwag = {
    'inputs': val_set_x,
    'targets': val_set_y,
    'targets_s': val_set_s,
}
test_kwag = {
    'inputs': test_set_x,
    'targets': test_set_y,
    'targets_s': test_set_s,
}

tra_provider = data_provider.w2w_Slider(batch_size=args.batch_size,
                                        shuffle=True, offset=offset, length=window_len, out_len=out_len)
val_provider = data_provider.w2w_Slider(batch_size=,
                                        shuffle=False, offset=offset, length=window_len, out_len=out_len)
test_provider = data_provider.w2w_Slider(batch_size=,
                                        shuffle=False, offset=offset, length=window_len, out_len=out_len)

m = model.DDNILM(window_len, out_len, devices_num).to(device)
_params = filter(lambda p: p.requires_grad, m.parameters())
optimizer = torch.optim.Adam(_params, lr=1e-4, weight_decay=1e-5)
lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

best_state_dict_path = ''
best_val_loss = float('inf')
best_val_epoch = -1
sumTime = 0
for epoch in range(args.n_epoch):
    starttime = time()
    train_loss, n_batch_train = 0, 0
    for l, batch in enumerate(tra_provider.feed(**tra_kwag)):
        m.train()
        optimizer.zero_grad()
        x_train, y_train, s_train = batch

        x_train = torch.tensor(x_train, dtype=torch.float, device=device)
        y_train = torch.tensor(y_train, dtype=torch.float, device=device)[:, :, dev]
        s_train = torch.tensor(s_train, dtype=torch.float, device=device).int()

        op_train, os_train = m(x_train)
        os_train = torch.reshape(os_train, (os_train.shape[0], out_len, devices_num, 2))
        op_train = torch.reshape(op_train, (os_train.shape[0], out_len))
        shape0 = os_train.shape[0]

        oss_train = F.softmax(os_train, dim=-1)

        os_train = os_train.flatten(0, 1)
        s_train = s_train.flatten(0, 1)

        o_train = op_train * oss_train[:, :, dev, 1]
        loss = F.mse_loss(o_train, y_train) + m.calc_crf_loss(os_train, s_train)

        os_train = torch.reshape(os_train, (shape0, out_len, devices_num, 2))
        s_train = torch.reshape(s_train, (shape0, out_len, devices_num))

        # train_focal = 0
        for i in range(devices_num):
            loss += m.calc_crf_loss1(os_train[:, :, i, :], s_train[:, :, i])
            # train_focal += m.focal(os_train[:, :, i, :], s_train[:, :, i].long())

        # loss += train_focal / devices_num
        loss += m.focal(os_train, s_train.long())

        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        n_batch_train += 1

    train_loss = train_loss / n_batch_train

    val_loss, n_batch_val = 0, 0
    with torch.no_grad():
        for l, batch in enumerate(val_provider.feed(**val_kwag)):
            m.eval()
            x_val, y_val, s_val = batch
            x_val = torch.tensor(x_val, dtype=torch.float, device=device)
            y_val = torch.tensor(y_val, dtype=torch.float, device=device)[:, :, dev]
            s_val = torch.tensor(s_val, dtype=torch.float, device=device).int()
            op_val, os_val = m(x_val)
            os_val = torch.reshape(os_val, (os_val.shape[0], out_len, devices_num, 2))
            op_val = torch.reshape(op_val, (op_val.shape[0], out_len))
            shape0 = os_val.shape[0]

            oss_val = F.softmax(os_val, dim=-1)

            os_val = os_val.flatten(0, 1)
            s_val = s_val.flatten(0, 1)

            o_val = op_val * oss_val[:, :, dev, 1]
            val_loss += F.mse_loss(o_val, y_val) + m.calc_crf_loss(os_val, s_val)

            os_val = torch.reshape(os_val, (shape0, window_len, devices_num, 2))
            s_val = torch.reshape(s_val, (shape0, window_len, devices_num))

            # val_focal = 0
            for i in range(devices_num):
                val_loss += m.calc_crf_loss1(os_val[:, :, i, :], s_val[:, :, i])
                # val_focal += m.focal(os_val[:, :, i, :], s_val[:, :, i].long())

            # val_loss += val_focal / devices_num
            val_loss += m.focal(os_val, s_val.long())
            n_batch_val += 1

    val_loss = (val_loss / n_batch_val).item()
    endtime = time()

    print('>>> Epoch {}: train BCE loss {:.6f}, val BCE loss {:.6f}'.format(epoch, train_loss, val_loss))
    print('    time of this Epoch {}'.format(endtime-starttime))
    sumTime += endtime-starttime

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_val_epoch = epoch
        if not os.path.exists('state_dict/'):
            os.mkdir('state_dict/')
        torch.save(m.state_dict(), best_state_dict_path)
    elif best_val_epoch + args.patience < epoch:
        print('>>> Early stopping')
        break

    print('    Best model is at epoch {}'.format(best_val_epoch))
    lr_scheduler.step(best_val_loss)
print('>>> Total time for train {}'.format(sumTime))

gt = test_set_y[:, dev]
pred = np.zeros((test_set_x.size))
m.load_state_dict(torch.load(best_state_dict_path))
m.eval()
datanum = 0
ave = np.ones((test_set_x.size)) * out_len
ave[:out_len - 1] = np.arange(1, out_len)
ave[-(out_len - 1):] = np.arange(out_len - 1, 0, -1)

ave_s = np.tile(ave, (devices_num, 1))
ave_s = ave_s.T
with torch.no_grad():
    for batch in test_provider.feed(**test_kwag):
        x_test, y_test, s_test = batch
        x_test = torch.tensor(x_test, dtype=torch.float, device=device)
        s_test = torch.from_numpy(np.vstack(s_test)).float().to(device)
        op_test, os_test = m(x_test)
        op_test = torch.reshape(op_test, (op_test.shape[0], out_len))
        os_test = torch.reshape(os_test, (os_test.shape[0], out_len, devices_num, 2))
        oss_test = F.softmax(os_test, dim=-1)
        s_test = torch.reshape(s_test, (os_test.shape[0], out_len, devices_num))
        op_test = op_test.flatten(0, 1)
        os_test = os_test.flatten(0, 1)
        oss_test = oss_test.flatten(0, 1)
        s_test = s_test.flatten(0, 1)
        o_test = op_test * oss_test[:, dev, 1]
        o_test = torch.reshape(o_test, (y_test.shape[0], out_len))
        batch_pred = o_test.cpu().numpy()
        for i in range(batch_pred.shape[0]):
            pred[datanum:datanum + out_len] += batch_pred[i]
            datanum += 1

pred = np.vstack(pred / ave)
pred = pred[:]

pred[pred <= 0.0] = 0.0
gt[gt <= 0.0] = 0.0

import metric
print('mae={}'.format(metric.get_abs_error(gt.flatten(), pred.flatten())))
print('RSME:{0}'.format(metric.get_rsme_error(gt.flatten(), pred.flatten())))
corr_matrix = np.corrcoef(gt.flatten()+1e-5, pred.flatten())
print('corr of pred and gt:{}'.format(corr_matrix[0, 1]))
print('F1:{0}'.format(metric.get_f1(gt.flatten(), pred.flatten(), 10)))