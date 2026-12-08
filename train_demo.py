import json
import torch
from inference import LABELS, sample, preprocess, model, ROOT

def dataset(start,n):
    x=[]; y=[]
    for i,label in enumerate(LABELS):
        for j in range(n):
            x.append(preprocess(sample(label,start+i*n+j))[0]); y.append(i)
    return torch.stack(x),torch.tensor(y)

def main():
    torch.manual_seed(42); torch.set_num_threads(2)
    x,y=dataset(0,300); xt,yt=dataset(10000,100)
    net=model(); opt=torch.optim.Adam(net.parameters(),lr=.003)
    for _ in range(12):
        for idx in torch.randperm(len(y)).split(64):
            opt.zero_grad(); loss=torch.nn.functional.cross_entropy(net(x[idx]),y[idx]); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): acc=(net(xt).argmax(1)==yt).float().mean().item()
    torch.save(net.state_dict(),ROOT/'shape_model.pt')
    (ROOT/'shape_metrics.json').write_text(json.dumps({'train_images':len(y),'test_images':len(yt),'test_accuracy':acc,'seed':42,'epochs':12},indent=2))
    print(acc)
if __name__=='__main__': main()
