import torch
import threshknot_decoder as tkd

def test_threshknot():
    # Create a 6x6 matrix with a simple pseudoknot
    # Pairs: (0, 3) and (1, 4). This is a crossing (pseudoknot)
    # L = 6
    P = torch.zeros((6, 6))
    
    # Helix 1: (0, 3)
    P[0, 3] = P[3, 0] = 0.9
    
    # Helix 2: (1, 4) - crosses Helix 1
    P[1, 4] = P[4, 1] = 0.85
    
    # Noise
    P[0, 5] = P[5, 0] = 0.4
    
    print("Input Probabilities:")
    print(P)
    
    pred = tkd.threshknot(P, theta=0.3, min_helix_length=1)
    print("\nThreshKnot Prediction (min_helix_length=1):")
    print(pred)
    
    # Both pairs should be kept since ThreshKnot allows pseudoknots!
    assert pred[0, 3] == 1.0
    assert pred[1, 4] == 1.0
    assert pred[0, 5] == 0.0  # Noise is filtered out because (0,3) is the max for row 0
    
    print("\nTest passed! Pseudoknot successfully predicted.")

if __name__ == "__main__":
    test_threshknot()
