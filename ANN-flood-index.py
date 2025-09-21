#F225730 - 23COB107 CW
import numpy as np
import random
import csv

#CONSTANTS easily modified for different network structures
INPUTS = 5
HIDDEN_NODES = 5
OUTPUT_NODES = 1
LEARNING_PARAM = 0.1
EPOCHS = 2000

#File Names
TRAINING_DATA = "FEHTrainingDataSelected.csv"
VALIDATION_DATA = "FEHValidationDataSelected.csv"
TESTING_DATA = "FEHTestingDataSelected.csv"


#Weights and Bias Matrices
#Bias is the first row of the matrices
#num of rows - inputs, num of columns - nodes
in_hid_matrix = np.zeros((INPUTS + 1, HIDDEN_NODES))
hid_out_matrix = np.zeros((HIDDEN_NODES + 1, OUTPUT_NODES))

#csv writer

class csv_writer:
    def __init__(self, filepath):
        self.filepath = filepath
        # Open the file in append mode so we can add to it without overwriting existing data
        self.file = open(self.filepath, 'a', newline='')
        self.writer = csv.writer(self.file)
    
    def write_result(self, c_output, result, position):
        # Position is column offset (0 for the first set, 2 for the second set)
        if position == 0:
            row = [c_output, result]
        else:  # Assuming position == 2 for the second set
            row = ['', '', c_output, result]
        self.writer.writerow(row)
    
    def close_file(self):
        if self.file:
            self.file.close()
        
#Assigns random weights and biases to all cells of matrix
def init_matrices():
    hid_range = 2/INPUTS
    out_range = 2/HIDDEN_NODES
    
    for i in range(INPUTS+1):
        for j in range(HIDDEN_NODES):
            rand_weight = random.uniform(-hid_range, hid_range)
            in_hid_matrix[i][j] = rand_weight
    for m in range(HIDDEN_NODES+1):
        for n in range(OUTPUT_NODES):
            rand_weight = random.uniform(-out_range, out_range)
            hid_out_matrix[m][n] = rand_weight

def run(data):
    with open(data, newline='') as train_data:
        t_reader = csv.reader(train_data, delimiter=' ', quotechar='|')
        next(t_reader)
        
        for i in range(351):
            
            row = next(t_reader)[0].split(",")
            backprop(row, data)
            #print(t_reader.line_num)
        
#----BACKPROPAGATION----
def backprop(row, type_data):
        row1 = cast_nparray_float(row)
        
        inputs_matrix = np.delete(row1,-1, axis=1) #excludes predictand from the predictors
        
        
        c_output = row1[0][-1] #correct value of the predictand
        
        #----FORWARD PASS----
        
        #calculate weighted sum from inputs to hidden nodes
        input_wsum = calc_wsum(inputs_matrix, in_hid_matrix)
        
        
        #output of all the hidden nodes
        hidden_nodes_output = calc_outputs(input_wsum)
        
        
        #calculate weighted sum from hidden to output nodes
        output_wsum = calc_wsum(hidden_nodes_output, hid_out_matrix)
        
        
        #output of the output node, U values
        result = calc_outputs(output_wsum)
        
        
        
        #----BACKWARD PASS----
        
        #calculate delta for output node
        out_fderiv = calc_first_deriv(result)
        out_delta = delta_output(c_output, result, out_fderiv)
        
        
        #calculate delta for all hidden nodes
        hnode_fderiv = calc_first_deriv(hidden_nodes_output)
        
        hnode_delta = delta_hidden(hid_out_matrix, out_delta, hnode_fderiv)
        
        #update weights
        update_weights(in_hid_matrix, hnode_delta, inputs_matrix)
        
        update_weights(hid_out_matrix, out_delta, hidden_nodes_output)
        #print(hid_out_matrix)
        
        #----SECOND FORWARD PASS TO CHECK FOR IMPROVEMENT----
        
        #calculate weighted sum from inputs to hidden nodes
        input_wsum2 = calc_wsum(inputs_matrix, in_hid_matrix)
        
        #output of all the hidden nodes
        hidden_nodes_output2 = calc_outputs(input_wsum2)
        
        
        #calculate weighted sum from hidden to output nodes
        output_wsum2 = calc_wsum(hidden_nodes_output2, hid_out_matrix)
        
        
        #output of the output node, U values
        result2 = calc_outputs(output_wsum2)
        
        csv_writer1 = csv_writer("analysingResults.csv")
        if type_data==VALIDATION_DATA:
            print(f"actual: {c_output}, result:{result2[0][0]}")
            csv_writer1.write_result(c_output, result2[0][0], 0)
        elif cycle==EPOCHS-1:
            print(f"actual: {c_output}, result:{result2[0][0]}")
            csv_writer1.write_result(c_output, result2[0][0], 2)
        csv_writer1.close_file()
        
        
def update_weights(weight_matrix, delta_matrix, inputs_matrix):
    for i in range(weight_matrix.shape[0]):
        for j in range(weight_matrix.shape[1]):
            old_weight = weight_matrix[i][j]
            delta_value = delta_matrix[0][j]
            if i==0:
                new_bias = old_weight + (LEARNING_PARAM * delta_value * 1)
                
                weight_matrix[i][j] = new_bias
            else:
                inputs_value = inputs_matrix[0][i-1]
                new_weight = old_weight + (LEARNING_PARAM * delta_value * inputs_value)
                #print(f"old: {old_weight}")
                #print(new_weight)
                weight_matrix[i][j] = new_weight
                
    
#applies sigmoid function to weighted sum and get new values of each hidden node
def calc_outputs(matrix):
    #print(f"len: {matrix}") # test
    new = matrix.copy()
    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            new[i][j] = sigmoid(matrix[i][j])
    return new

def calc_first_deriv(matrix):
    deriv = matrix.copy()
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            x = matrix[i, j]
            deriv[i][j] = x * (1-x)
    return deriv

#different formulas to calculate delta for hidden and output nodes
def delta_output(c_output, node_output, node_fderiv):
    return (c_output - node_output)* node_fderiv

def delta_hidden(weights, outdelta, deriv):
    no_bias_weights = np.delete(weights, 0, axis=0)
    deltas = np.zeros_like(deriv)
    
    for i in range(deriv.shape[1]):
        deltas[0,i] = deriv[0,i] * outdelta * weights[i,0]
    
    return deltas

def sigmoid(x):
    return 1/(1+np.exp(-x))

#calculates weighted sum of all nodes in the network except the output 
def calc_wsum(inputs, weights):
    #requires bias weight of 1 at start of array
    bias = 1
    bias_input = np.insert(inputs, 0, bias, axis=1)
    
    #Dimensions of input matrix: 1 x INPUTS+1 | weights: INPUTS+1 x HIDDEN_NODES 
    wsum = np.dot(bias_input, weights)
    return wsum
    
#used to convert read string into a float from the file 
def cast_nparray_float(array):
    try:
        #print(array)
        for i in range(len(array)):
            float_i = float(array[i])
            array[i]=float_i
        return np.array([array])
    except:
        print("ERROR in Casting Array to Float")
        
init_matrices()

#uses EPOCHS to change the amount of cycles, it will train on the data
print("TRAINING----")
for cycle in range(EPOCHS):
    run(TRAINING_DATA)
    
#cycles once through validation to check efficacy of MLP
print("VALIDATION----")
run(VALIDATION_DATA)