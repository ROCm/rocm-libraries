* [RNN] Fixed padded ReLU, tanh, and GRU forward and backward-data execution staging unused
  cell-state buffers outside the space reserved for layout conversion. Only LSTM stages cell states
  and cell-state gradients.
