import torch
import train_probe_physics as tpp

def test_log_residual_head():
    B, L, D = 2, 10, 768
    emb = torch.randn(B, L, D)
    v_bpp = torch.rand(B, L, L)
    e_bpp = torch.rand(B, L, L)
    shape_mat = torch.rand(B, L, L)
    
    probe = tpp.build_log_residual_multi_engine_probe_head(in_dim=D)
    
    # Check initial parameter values
    assert probe.w_vienna.item() == 1.0
    assert probe.w_eterna.item() == 1.0
    
    logits = probe(emb, v_bpp, shape_mat, e_bpp)
    print("Logits shape:", logits.shape)
    assert logits.shape == (B, L, L)
    
    # Compute dummy loss and backprop
    target = torch.randint(0, 2, (B, L, L)).float()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    loss.backward()
    
    print("w_vienna grad:", probe.w_vienna.grad)
    print("w_eterna grad:", probe.w_eterna.grad)
    
    assert probe.w_vienna.grad is not None
    assert probe.w_eterna.grad is not None
    
    print("Test passed! Option C Log-Residual Probe Head is fully functional and receives gradients.")

if __name__ == "__main__":
    test_log_residual_head()
