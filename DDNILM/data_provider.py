# -*- coding: utf-8 -*-

import numpy as np


class w2w_Slider(object):

    def __init__(self, batch_size, shuffle, offset, length, out_len):

        self.batchsize = batch_size
        self.shuffle = shuffle
        self.offset = offset
        self.length = length
        self.out_len = out_len

    def feed(self, inputs, targets, targets_s):


        max_batchsize = inputs.size - self.length + 1
        if self.batchsize < 0:
            self.batchsize = max_batchsize

        indices = np.arange(max_batchsize)
        if self.shuffle:
            np.random.shuffle(indices)

        for start_idx in range(0, max_batchsize, self.batchsize):
            excerpt = indices[start_idx:start_idx + self.batchsize]

            yield np.array([inputs[idx:idx + self.length] for idx in excerpt]), \
                  np.array([targets[idx + self.offset - (self.out_len // 2): idx + self.offset + (self.out_len - self.out_len // 2)] for idx in excerpt]), \
                  np.array([targets_s[idx + self.offset - (self.out_len // 2): idx + self.offset + (self.out_len - self.out_len // 2)] for idx in excerpt])