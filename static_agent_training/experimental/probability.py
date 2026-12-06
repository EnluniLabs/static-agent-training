"""Shared numerically stable probability utilities."""
import math
def softmax(row):
 peak=max(row);values=[math.exp(v-peak) for v in row];total=sum(values);return [v/total for v in values]
