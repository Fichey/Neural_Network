import os
import csv
import numpy as np
from abc import ABC, abstractmethod

class Sequential:
    def __init__(self, *args, **kwargs):
        self.layers_and_activations = list(args)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        for element in self.layers_and_activations:
            x = element.activate(x)
        return x

class Layer(ABC):
    @abstractmethod
    def activate(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Subclasses must implement this method")
    
class Activation(ABC):
    @abstractmethod
    def activate(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Subclasses must implement this method")
    
class LinearLayer(Layer):
    def __init__(self, input_size: int, output_size: int, weights: np.ndarray = None, bias: np.ndarray = None):
        self.input_size = input_size
        self.output_size = output_size
        self.weights = weights if weights is not None else np.ones((input_size, output_size))
        self.bias = bias if bias is not None else np.zeros((output_size, 1))
        
    def activate(self, x: np.ndarray) -> np.ndarray:
        return np.dot(self.weights.T, x) + self.bias
    
    def setweights(self, weights: np.ndarray):
        self.weights = weights
    
    def setbiases(self, biases: np.ndarray):
        self.biases = biases
        
    
class Sigmoid(Activation):
    def activate(self, x: np.ndarray) -> np.ndarray:
        return 1/(1 + np.exp(-x))


# model1 = Sequential(LinearLayer(1,5), Sigmoid(), LinearLayer(5,1))
# model2 = Sequential(LinearLayer(1,10), Sigmoid(), LinearLayer(10,1))
# model3 = Sequential(LinearLayer(1,5), Sigmoid(), LinearLayer(5,5), Sigmoid(), LinearLayer(5,1))

# print(model1.forward(np.array([[1]])))
# print(model2.forward(np.array([[1]])))
# print(model3.forward(np.array([[1]])))

model1_w0_simple = np.array([[-15.009941, -14.58149 , -12.493481, -13.039275, -16.137747]],
      dtype=np.float32)
model1_b0_simple = np.array([[18.299221],
       [17.677702],
       [14.196568],
       [13.315187],
       [14.567644]], dtype=np.float32)
model1_w1_simple = np.array([[-22.989052],
       [-22.987923],
       [-24.015413],
       [-23.83108 ],
       [-23.198387]], dtype=np.float32)
model1_b1_simple = np.array([[39.927036]], dtype=np.float32)


model2_w0_simple = np.array([[ 3.6162145 , -3.5345225 ,  3.5980322 ,  2.932874  ,  2.9904687 ,
         3.715972  , -7.1467104 ,  3.0475225 ,  3.9844322 ,  0.41999057]],
      dtype=np.float32)
model2_b0_simple = np.array([[ -3.4161775],
       [ 12.077171 ],
       [ -1.9957577],
       [-29.271027 ],
       [-29.839897 ],
       [ -3.4707768],
       [ 24.243446 ],
       [ -1.4124166],
       [ -4.0971637],
       [ -3.5305457]], dtype=np.float32)
model2_w1_simple = np.array([[  0.2814642 ],
       [ 11.972201  ],
       [ -0.02650319],
       [ -1.2251161 ],
       [ -1.311731  ],
       [  0.06674699],
       [-12.349588  ],
       [  0.15394825],
       [  0.06494666],
       [  2.5382    ]], dtype=np.float32)
model2_b1_simple = np.array([[-0.22692616]], dtype=np.float32)

model3_w0_simple = np.array([[-4.3205013,  2.5643353,  1.5614223, -2.9826126, -4.415797 ]],
      dtype=np.float32)
model3_b0_simple = np.array([[14.78392  ],
       [-2.7852354],
       [-1.0599844],
       [15.469688 ],
       [ 9.407861 ]], dtype=np.float32)
model3_w1_simple = np.array([[ -6.4570627 ,  13.518386  ,  -4.182744  ,   3.7129269 ,
         -4.5521955 ],
       [  1.8892864 ,   3.913876  ,   2.2346697 ,  -0.6074374 ,
          1.2219495 ],
       [  1.4810121 ,   3.9873462 ,   2.209434  ,  -0.49586803,
          0.78576267],
       [ -1.376599  , -16.617552  , -15.443148  ,  -0.55891174,
          3.6876104 ],
       [ -6.029637  , -19.020426  ,  -3.8947194 ,   4.377985  ,
         -4.0268955 ]], dtype=np.float32)
model3_b1_simple = np.array([[ 2.0280383],
       [ 4.341092 ],
       [ 2.6238146],
       [-1.2326235],
       [ 0.4022427]], dtype=np.float32)
model3_w2_simple = np.array([[ 0.9204132],
       [-2.4028034],
       [ 0.8171284],
       [-0.155841 ],
       [ 1.1799662]], dtype=np.float32)
model3_b2_simple = np.array([[-0.05055962]], dtype=np.float32)

def run_and_mse(model, x, y):
    predictions = [model.forward(x_) for x_ in x]
    print(predictions)
    print(y)
    mse = np.mean((np.array(predictions) - y) ** 2)
    return mse, predictions


file_path = './regression/square-simple-training.csv'
if not os.path.exists(file_path):
    print(f"Error: Could not find {file_path}. Please check the path.")
    exit()

parsed_data = []
with open(file_path, 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    header = next(reader) 
    
    for row in reader:
        # csv.reader automatically strips the quotes, leaving just the string number
        parsed_data.append([float(row[0]), float(row[1]), float(row[2])])

data = np.array(parsed_data)
x_test_simple = data[:, 1] # Shape (N, 1)
y_test_simple = data[:, 2] # Shape (N, 1)

print(x_test_simple.shape)

model1 = Sequential(LinearLayer(1,5, weights=model1_w0_simple, bias=model1_b0_simple),
                    Sigmoid(),
                    LinearLayer(5,1, weights=model1_w1_simple, bias=model1_b1_simple))
model2 = Sequential(LinearLayer(1,10, weights=model2_w0_simple, bias=model2_b0_simple),
                    Sigmoid(),
                    LinearLayer(10,1, weights=model2_w1_simple, bias=model2_b1_simple))
model3 = Sequential(LinearLayer(1,5, weights=model3_w0_simple, bias=model3_b0_simple),
                    Sigmoid(),
                    LinearLayer(5,5, weights=model3_w1_simple, bias=model3_b1_simple),
                    Sigmoid(),
                    LinearLayer(5,1, weights=model3_w2_simple, bias=model3_b2_simple))

print(f"Model 1 MSE: {run_and_mse(model1, x_test_simple, y_test_simple)}")
# print(f"Model 2 MSE: {run_and_mse(model2, x_test_simple, y_test_simple)}")
# print(f"Model 3 MSE: {run_and_mse(model3, x_test_simple, y_test_simple)}")

print(model1.layers_and_activations[0].weights)
print(model1.layers_and_activations[0].bias)
print(model1.layers_and_activations[2].weights)
print(model1.layers_and_activations[2].bias)

print(x_test_simple[0])
print("===============")
print(model1.layers_and_activations[0].activate(x_test_simple[0]))
print(model2.forward(x_test_simple[0]), y_test_simple[0])