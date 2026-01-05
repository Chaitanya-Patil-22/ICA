from scipy.io import wavfile
import numpy as np

mic1 = wavfile.read("mic1.wav")
mic2 = wavfile.read("mic2.wav")

x1=mic1[1]
x2=mic2[1]

X = np.column_stack((x1, x2))

# normalize
X /= np.max(np.abs(X))

# center
X -= X.mean(axis=0)

np.save("artifact/X.npy",X)

