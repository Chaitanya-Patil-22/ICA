import numpy as np
from scipy.io import wavfile

W=np.load("artifact/W.npy")
X=np.load("artifact/X.npy")

S= X @ W.T

speaker1 = S[:, 0]
speaker2 = S[:, 1]

#normalizing
speaker1 /= np.max(np.abs(speaker1))
speaker2 /= np.max(np.abs(speaker2))

#sampling rate
fs, _ = wavfile.read("mic1.wav")

#creating WAV files
wavfile.write("speaker1_est.wav", fs, speaker1.astype(np.float32))
wavfile.write("speaker2_est.wav", fs, speaker2.astype(np.float32))