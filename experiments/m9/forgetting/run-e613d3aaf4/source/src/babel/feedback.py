"""Interactive reward-only learning boundary: learner cannot access target index."""
import torch


def sample_action(receiver,candidates,messages,generator):
    logits=receiver(candidates,messages)
    probabilities=logits.softmax(-1)
    action=torch.multinomial(probabilities,1,generator=generator).squeeze(-1)
    log_probability=logits.log_softmax(-1).gather(1,action[:,None]).squeeze(1)
    return action,log_probability,logits


def reward_loss(log_probability,success_bit,baseline):
    """Only binary outcome and previous reward baseline reach this objective."""
    return -((success_bit.detach()-baseline)*log_probability).mean()


def update_baseline(baseline,success_bit):
    return .9*baseline+.1*float(success_bit.float().mean())


def feedback_step(receiver,optimizer,candidates,messages,evaluator,baseline,generator,reference=None):
    """Evaluator returns only success bits; reference explicitly opts into JF."""
    receiver.train(); optimizer.zero_grad()
    action,log_probability,logits=sample_action(receiver,candidates,messages,generator)
    success=evaluator(action).detach()
    loss=reward_loss(log_probability,success,baseline)
    if reference is not None:
        loss=loss+torch.nn.functional.cross_entropy(logits,reference)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(receiver.parameters(),5)
    optimizer.step()
    return float(loss.detach()),update_baseline(baseline,success),float(success.mean())
