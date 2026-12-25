import os
import numpy as np
import scipy.io
import pandas as pd
# import matlab.engine


# How to install matlab engine: https://www.mathworks.com/help/matlab/matlab_external/install-the-matlab-engine-for-python.html


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def genData(jitter):
  
    points = np.loadtxt(os.path.join(DATA_DIR, "points.txt"))       
    labels_deterministic = np.loadtxt(os.path.join(DATA_DIR, "labels.txt"))
    return labels_deterministic, points
