- [numpy isn't too bad at all:]
  - remember that numpy enforces types, avoids iteration, moves data into contigious blocks in C to remove pointer chases
<!--
np.max(x)                          # ()     → 6
np.max(x, keepdims=True)           # (1, 1) → [[6]]
np.max(x, axis=1)                  # (2,)   → [3, 6]
np.max(x, axis=1, keepdims=True)   # (2, 1) → [[3], [6]]   ← what softmax needs

np.max(x, axis=0)                  # (3,)   → [4, 5, 6]
np.max(x, axis=0, keepdims=True)   # (1, 3) → [[4, 5, 6]]

axis=0 by column, axis=1 by row
keepdims doesn't collapse the tensor into a 1d vector
usually you want to use 

ultimately so axis is for the actual arithemtic, keepdims is for the shape

-->
  - any fetches. you can prefetch as well with numpy.
- [softmax] (activation function):
  - formula: e^xi / SUM j=1->n e^xj
- [activation function:] introduces non-linearity to help the model learn complex new patterns
  - location: applied to the output of neurons in both hidden and output layers
  - impact: decides whethere a neuron should fire based on the weighted sum of inputs
  - requirement: must be differentiable to allow for propagation
- [loss function]: quantifies the error between predicted and actual values
  - location: applied at the very end of the training phase
  - impact: guides the [optimizer] to update weights and biases to reduce error
  - requirement: must be a single scalar value that the model can minimize
- [weights / biases]:
  - weights: numerical values that control the strength of connections between neurons, deciding how much influence an input has on the output. high weights mean that the input feature is important.
  - biases: additional trainable parameters added to the weighted sum (W x X) + b that allow the activation function to be shifted left or right. allows to represent data that doesn't pass through the origin.
- [optimizer]:
  - predicts a gradient (derivative, can think of it like a blame score) for every single weight and bias
    - if changing weight A by a tiny amount dramatically changes error, it gets a high error (high importance)
    - if changing weight B does almost nothing, it has a small gradient
  - [how is the adjustment made to weights and biases?]
    - gradient: the steeper the hill (bigger the error), the larger the nudge in gradient descent
    - the learning rate: small number (0.001) that you set. safety multiplier so model doesnt overshoot
  - [loss function role]
    - the loss function tells the optimizer the error
    - loss function: "you missed by 50 points"
    - [optimizer: "to fix those 50 points, adjust weight A this much and bias B this much]
    - adjustment: new weight = old weight - (learning_rate * gradient)
- [cross entropy loss]:
  - cross-entropy asks "how surprised is this model when it sees the true answer?" if model predicted p = 0.99 for correct class, the surprise is -log(0.99), not surprising.
  - labels (sparse, shape (4,)):      [2, 0, 4, 1]
  - labels (one-hot, shape (4, 5)):  [[0, 0, 1, 0, 0],   ← image 0, hot at class 2
                                      [1, 0, 0, 0, 0],   ← image 1, hot at class 0
                                      [0, 0, 0, 0, 1],   ← image 2, hot at class 4
                                      [0, 1, 0, 0, 0]]   ← image 3, hot at class 1

[FORWARD PASS]
- [linear pass]:
  - X (data matrix) @ w (weights of the neurons at the layer, one column = one neuron) + b (bias)
  - add nonlinearity (relu, gelu, etc) A = relu(X)
  - this adds to the feed-forward model in MLP (multi layer perceptron):
    - input → (X @ W + b) → activation → (X @ W + b) → activation → ... → output
- [why nonlinearity?]:
  - nonlinearity allows the layers to fit nonlinear data. without activation function, linear layers collapse algebraically into a single linear layer. so depth gives you nothing, you just learn linearly seperable functions. 
- [activation function review]:
  - ReLU does the simplest non linearity addition by setting everything below 0 to 0, and leaving everything above 0 alone. that single kink, applied independelty to each neuron's output, is enough to make the network universal **called bending the input space, representing curved decision boundaries**. just one bend to the function can make it nonlinear
    - a function is linear if it satisfies f(a + b) = f(a) + f(b) for all inputs.
    - ReLU: f(-1) = 0, f(2) = 2. so f(-1) = f(2) = 0 + 2 = 2. but f(-1 + 2) = f(1) = 1
  - [implementation in numpy]:
    - np.maximum(0, x). elementwise comparison, preserves shape
    - np.max(x, axis=1, keepdims=1). **WRONG** finds the single mxa value across specificed axis
  - [universal approximation theorem]: The universal approximation theorem says: a feed-forward network with one hidden layer and a nonlinearity can approximate any continuous function, given enough neurons.
  - one forward pass creates one scalar loss

[BACKPROP]:
- backprop applies chain rule to compute how much each parameter should change to reduce loss, by walking the network backward layer by layer (how much each layer contributes to the loss)
- if y = f(g(x)), dy/dx = (dy/dg) * (dg/dx)
- for a deep network, you have a chain loss(softmax(linear(X))). the gradient w.r.t X is the product of derivatives along the chain. backprop computes those derivatives in reverse order so you dont redo work.
- math for it: L = -log(P[correct_class])
- softmax is entered once at the last layer, then propagates as a transformed dZ
- in the loop you need to find the gradient of softmax - labels

- [BACKWARD PASS FX]:
  - kickoff: dZ at the last layer = (P - Y) / N
    - P = softmax(logits) from cache, Y = one-hot labels (handled via fancy indexing dZ[arange(N), labels] -= 1)
    - /N matches the .mean() in the loss
  - shape of dZ: (N, num_classes), gradient at each layer's pre-activation
  - dZ is the BATON. enters the loop, transforms layer by layer, gets handed to the next iteration
  - per layer, going backward (i = last → 0):
    - dW = cache['A'][i].T @ dZ → weight gradient (captured for update)
    - db = dZ.sum(axis=0) → bias gradient (captured for update)
    - if i > 0: transform dZ to previous layer's gradient
      - dA_prev = dZ @ W[i].T → gradient back through linear (W's local derivative is W.T)
      - dZ = dA_prev * (cache['A'][i] > 0) → gradient back through ReLU (ReLU's local derivative is the mask)
    - update: W[i] -= lr * dW, b[i] -= lr * db
  - order matters: read W[i] for dA_prev BEFORE updating W[i]
  - shapes force the math: dW must match W shape, db must match b shape, only one matmul + transpose pattern produces each

[BIAS]:
- bias is per layer, not shared among layers
- dB = dZ.sum(axis=0)

[Weight init]:
- D_in = # of input features per example = number of rows in W.
- D_out= # of output fwatures per example
- In a linear layer Z = X @ W + b,
  - X has shape (N, D_in) - N examples, each with D_in features
  - W has shape (D_in, D_out)

[SOME TRIVIA PROBLEMS]:
- initialization:
  - what happens if you intialize all weights to 0?
    - each neuron in a layer computes the same output -> gets the same gradient -> updates identically forever. the network is effectively a single neuron per layer. this is called a symmetry problem. **random init breaks it**
  - what happens if you intialize weights too large?
    - activations explode through the layers, gradients explode in backward, you can overflow past float32 from one layer to the next
  - what happens if you intialize weights too small?
    - activations shrink to 0 through layers, gradients vanish in backward and the network doesn't learn
