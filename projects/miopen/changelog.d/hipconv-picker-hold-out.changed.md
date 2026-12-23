* [Convolution] ConvHipConv no longer uses the AI performance-config picker and runs hipconv's
  top-ranked configuration on every GPU. The picker's ConvHipConv model was trained on hipconv v0.5
  configurations, whose records do not match hipconv v0.6's.
