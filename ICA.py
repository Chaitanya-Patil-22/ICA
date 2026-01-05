import numpy as np

X=np.load("artifact/X.npy")
#X[time][mic no] time [0,80000-1], mic no [0,1]



W = np.random.randn(2, 2)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))


alpha=.01
iteration=100

for _ in range(iteration):
    for t in range(X.shape[0]):
        x=X[t].reshape(2,1) # 2,1
        wx= W @ x#  2,2 x 2,1 = 2,1
        g= sigmoid(wx)#2,1

        W += (alpha/80000) * (((1 - 2*g) @ x.T )+ np.linalg.inv(W.T))



print (W)

np.save("artifact/W.npy",W)