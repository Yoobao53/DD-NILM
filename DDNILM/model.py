# coding=gbk
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
from crf import CRF
from focal_loss import FocalLoss_cro


class DDNILM(nn.Module):
    def __init__(self, window_len, out_len, devices_num):
        super(appliances_on3, self).__init__()
        self.conv1_p = nn.Conv1d(1, 30, 11, padding=5)
        self.conv2_p = nn.Conv1d(30, 30, 9, padding=4)
        self.conv3_p = nn.Conv1d(30, 40, 7, padding=3)
        self.conv4_p = nn.Conv1d(40, 50, 5, padding=2)
        self.conv5_p = nn.Conv1d(50, 50, 5, padding=2)
        self.fc1_p = nn.Linear(50 * window_len, 1024)
        self.fc2_p = nn.Linear(1024, out_len)

        self.maxpool1 = nn.Sequential(
            nn.Conv1d(1, 64, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, stride=2)
        )

        self.maxpool2 = nn.Sequential(
            nn.Conv1d(64, 128, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 128, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, stride=2)
        )

        self.maxpool3 = nn.Sequential(
            nn.Conv1d(128, 256, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(256, 256, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, stride=2)
        )

        self.maxpool4 = nn.Sequential(
            nn.Conv1d(256, 512, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2, stride=2)
        )

        self.maxpool5 = nn.Sequential(
            nn.Conv1d(512, 512, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, 3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, 3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )

        self.dense = nn.Sequential(
            nn.Linear(512 * (window_len // (2 ** 4)), 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, out_len * devices_num * 2)
        )

        self.crf = CRF(num_tags=2, batch_first=True)
        self.crf1 = CRF(num_tags=2, batch_first=True)

        self.focal_loss = FocalLoss_cro(alpha=0.75, gamma=2.0, reduction='mean')

    def calc_crf_loss(self, out, tgt):
        return -self.crf(out, tgt, reduction='mean')
    def calc_crf_loss1(self, out, tgt):
        return -self.crf1(out, tgt, reduction='mean')
    
    def decode(self, out):
        return self.crf.decode(out)

    def focal(self, inputs, targets):
        return self.focal_loss(inputs, targets)


    def forward(self, x):
        x = x.unsqueeze(1)
        y = x
        x = F.relu(self.conv1_p(x))
        x = F.relu(self.conv2_p(x))
        x = F.relu(self.conv3_p(x))
        x = F.relu(self.conv4_p(x))
        x = F.relu(self.conv5_p(x))
        x = x.flatten(-2, -1)
        x = F.relu(self.fc1_p(x))
        x = self.fc2_p(x)

        pool1 = self.maxpool1(y)
        pool2 = self.maxpool2(pool1)
        pool3 = self.maxpool3(pool2)
        pool4 = self.maxpool4(pool3)
        pool5 = self.maxpool5(pool4)
        flat = pool5.flatten(-2, -1)
        class_ = self.dense(flat)

        return x, class_