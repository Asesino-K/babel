"""Role-controlled grounded adaptation, with explicit per-role update counts."""
import torch


def trainable_roles(arm,step):
    if arm=='receiver': return False,True
    if arm=='sender': return True,False
    if arm=='alternating': return step%2==0,step%2==1
    if arm=='joint': return True,True
    if arm=='frozen': return False,False
    raise ValueError('unknown adaptation arm')


def grounded_role_step(sender,receiver,sender_optimizer,receiver_optimizer,target,candidates,label,arm,step):
    learn_s,learn_r=trainable_roles(arm,step)
    sender.requires_grad_(learn_s); receiver.requires_grad_(learn_r)
    sender.train(learn_s); receiver.train(learn_r)
    sender_optimizer.zero_grad(); receiver_optimizer.zero_grad()
    message=sender(target)
    logits=receiver(candidates,message)
    loss=torch.nn.functional.cross_entropy(logits,label)
    if learn_s or learn_r:
        loss.backward()
        for enabled,model,optimizer in [(learn_s,sender,sender_optimizer),(learn_r,receiver,receiver_optimizer)]:
            if enabled:
                torch.nn.utils.clip_grad_norm_(model.parameters(),5)
                optimizer.step()
    return float(loss.detach()),int(learn_s),int(learn_r)
