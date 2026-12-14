package test

import (
	"digit-recognizer/utils"
	"math"
	"reflect"
	"testing"
)

func TestMatmul(t *testing.T) {
	tests := []struct {
		name string
		matA [][]float64
		matB [][]float64
		want [][]float64
	}{
		{
			name: "2x2 times 2x2",
			matA: [][]float64{{1, 2}, {3, 4}},
			matB: [][]float64{{5, 6}, {7, 8}},
			// [1*5+2*7, 1*6+2*8] = [19, 22]
			// [3*5+4*7, 3*6+4*8] = [43, 50]
			want: [][]float64{{19, 22}, {43, 50}},
		},
		{
			name: "identity matrix leaves input unchanged",
			matA: [][]float64{{1, 2}, {3, 4}},
			matB: [][]float64{{1, 0}, {0, 1}},
			want: [][]float64{{1, 2}, {3, 4}},
		},
		{
			name: "non-square 2x3 times 3x2",
			matA: [][]float64{{1, 2, 3}, {4, 5, 6}},
			matB: [][]float64{{7, 8}, {9, 10}, {11, 12}},
			// row0: [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
			// row1: [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
			want: [][]float64{{58, 64}, {139, 154}},
		},
		{
			name: "row vector times column vector yields 1x1",
			matA: [][]float64{{1, 2, 3}},
			matB: [][]float64{{4}, {5}, {6}},
			want: [][]float64{{32}}, // 1*4 + 2*5 + 3*6
		},
		{
			name: "zero matrix",
			matA: [][]float64{{0, 0}, {0, 0}},
			matB: [][]float64{{1, 2}, {3, 4}},
			want: [][]float64{{0, 0}, {0, 0}},
		},
		{
			name: "mismatched dimensions returns nil",
			matA: [][]float64{{1, 2}, {3, 4}},
			matB: [][]float64{{1, 2, 3}},
			want: nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := utils.Matmul(tt.matA, tt.matB)
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("matmul(%v, %v) = %v, want %v", tt.matA, tt.matB, got, tt.want)
			}
		})
	}
}

func TestCrossEntropyLoss(t *testing.T) {
	uniform := make([]float64, 10)
	for i := range uniform {
		uniform[i] = 0.1
	}

	tests := []struct {
		name        string
		predictions []float64
		label       int
		want        float64
	}{
		{
			name:        "certain and correct gives zero loss",
			predictions: []float64{0, 0, 1, 0},
			label:       2,
			want:        0,
		},
		{
			name:        "half confidence on correct class",
			predictions: []float64{0.5, 0.25, 0.25},
			label:       0,
			want:        math.Ln2, // -log(0.5)
		},
		{
			name:        "uniform guess over 10 digits gives ln(10)",
			predictions: uniform,
			label:       7,
			want:        math.Log(10), // ~2.302, expected loss of an untrained network
		},
		{
			name:        "confident and wrong gives large loss",
			predictions: []float64{0.99, 0.01},
			label:       1,
			want:        -math.Log(0.01), // ~4.605
		},
		{
			name:        "label 0 reads index 0",
			predictions: []float64{0.8, 0.1, 0.1},
			label:       0,
			want:        -math.Log(0.8),
		},
		{
			name:        "label 9 reads last index",
			predictions: []float64{0, 0, 0, 0, 0, 0, 0, 0, 0.75, 0.25},
			label:       9,
			want:        -math.Log(0.25),
		},
		{
			name:        "zero probability is clamped to finite loss",
			predictions: []float64{1, 0},
			label:       1,
			want:        -math.Log(1e-12), // ~27.63, not +Inf
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := utils.CrossEntropyLoss(tt.predictions, tt.label)
			if math.IsNaN(got) || math.IsInf(got, 0) {
				t.Fatalf("CrossEntropyLoss(%v, %d) = %v, want finite value", tt.predictions, tt.label, got)
			}
			if math.Abs(got-tt.want) > 1e-9 {
				t.Errorf("CrossEntropyLoss(%v, %d) = %v, want %v", tt.predictions, tt.label, got, tt.want)
			}
		})
	}
}

// Only the probability assigned to the correct class should affect the loss.
func TestCrossEntropyLossIgnoresOtherClasses(t *testing.T) {
	a := []float64{0.4, 0.3, 0.3}
	b := []float64{0.4, 0.6, 0.0}
	lossA := utils.CrossEntropyLoss(a, 0)
	lossB := utils.CrossEntropyLoss(b, 0)
	if math.Abs(lossA-lossB) > 1e-12 {
		t.Errorf("loss differs with same p[label]: %v vs %v", lossA, lossB)
	}
}

// Higher confidence in the correct class must always give lower loss.
func TestCrossEntropyLossDecreasesWithConfidence(t *testing.T) {
	prev := math.Inf(1)
	for _, p := range []float64{0.01, 0.1, 0.3, 0.5, 0.9, 1.0} {
		loss := utils.CrossEntropyLoss([]float64{p, 1 - p}, 0)
		if loss >= prev {
			t.Errorf("loss did not decrease: p=%v gave %v, previous was %v", p, loss, prev)
		}
		prev = loss
	}
}
