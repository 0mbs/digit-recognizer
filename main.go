package main

import (
	"digit-recognizer/utils"
	"fmt"
	"math/rand"
	"math"
)

type Dataset struct {
	Images [][]float64 // 28x28 float64 values in range [0, 1]
	Labels []int32 // 0-9
}

type Layer struct {
	Weight [][]float64
	Bias []float64
}

type Network struct {
	Layers []Layer
}

func generateRandomWeights(row int, col int, limit float64) [][]float64 {
	mat := make([][]float64, row)
	for i := range mat {
		mat[i] = make([]float64, col)
		for j := range mat[i] {
			mat[i][j] = (rand.Float64()*2 - 1) * limit
		}
	}
	return mat
}

func generateRandomBiases(row int) []float64 {
	return make([]float64, row)
}

func initLayer(inputSize int, outputSize int) Layer {
	limit := math.Sqrt(6.0 / float64(inputSize + outputSize))
	weightMatrix := generateRandomWeights(inputSize, outputSize, limit)
	biasVector := generateRandomBiases(outputSize)
	layer := Layer{Weight: weightMatrix, Bias: biasVector}
	return layer
}

// return simple 3 layer neural net with 2 hidden layers and 1 output layer
func createNetwork() Network {
	nn := Network{make([]Layer, 3)}
	nn.Layers[0] = initLayer(784,16)
	nn.Layers[1] = initLayer(16, 16)
	nn.Layers[2] = initLayer(16, 10)
	return nn
}

func forwardPass(layer Layer, input [][]float64) []float64 {
	multiplied := utils.Matmul(input, layer.Weight)
	outputVector := utils.Add(multiplied[0], layer.Bias)

	fmt.Printf("multiplied dimensions: %dx%d\n", len(multiplied), len(multiplied[0]))
	return outputVector
}

func main() {
	images, err := utils.ReadIDXFile("data/train-images-idx3-ubyte")
	if err != nil {
		fmt.Printf("Error reading images: %v\n", err)
		return
	}
	labels, err := utils.ReadLabels("data/train-labels-idx1-ubyte")
	if err != nil {
		fmt.Printf("Error reading labels: %v\n", err)
		return
	}
	fmt.Printf("Loaded %d images and %d labels\n", len(images), len(labels))
	fmt.Printf("First label: %d\n", labels[0])

	// --------------------
	// extract the first set of activations (784 nodes) and pass them into
	// feedforward neural net which consists of 2 hidden layers (784 -> 16 -> 16).
	// The output layer has 10 nodes (16 -> 10) which corresponds to the 10 digits (0-9).
	input := images[0]
	mat := make([][]float64, 1)
	mat[0] = input 
	network := createNetwork()

	// Input Layer -> 1st Hidden Layer
	first_hiddenLayer := forwardPass(network.Layers[0], mat)
	activated_first := utils.Activate(first_hiddenLayer)

	mat[0] = activated_first
	
	// 1st Hidden Layer -> 2nd Hidden Layer
	second_hiddenLayer := forwardPass(network.Layers[1], mat)
	activated_second := utils.Activate(second_hiddenLayer)

	mat[0] = activated_second

	// 2nd Hidden Layer -> Output Layer
	output := forwardPass(network.Layers[2], mat)
	softmaxedOutput := utils.SoftMaxVec(output)

	fmt.Printf("activation before: %d, after: %d\n", len(input), len(output))
	fmt.Printf("output: %v\n", softmaxedOutput)

	loss := utils.CrossEntropyLoss(softmaxedOutput, labels[0])
	fmt.Printf("loss: %v", loss)
}