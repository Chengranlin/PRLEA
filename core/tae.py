import math
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self,cross=False):
        super().__init__()
        self.cross=cross
        self.q = nn.Linear(100,100,bias=False)
        self.k = nn.Linear(100,100,bias=False)
        self.v = nn.Linear(100,100,bias=False)
        self.out = nn.Linear(100,100,bias=False)

    def forward(self, x, memory, mask):
        batch,q_length=x.shape[:2]
        def heads(tensor):

            if self.cross and batch!=1:
                length=tensor.size(1)
                return tensor.transpose(1,2).contiguous().reshape(25,4,length,batch).permute(3,1,2,0)
            return tensor.reshape(*tensor.shape[:2],25,4).permute(0,3,1,2)
        q,k,v = heads(self.q(x)),heads(self.k(memory)),heads(self.v(memory))
        if batch!=1:

            mask=mask.squeeze(1).repeat(4,1,1).reshape(batch,4,*mask.shape[-2:])
        if q.is_cuda:
            q,k,v = (F.pad(t,(0,7)).contiguous() for t in (q,k,v))
        attended = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=.2)

        attended=attended[...,:25].reshape(4,batch,q_length,25)
        combined=attended.permute(1,2,3,0).reshape(batch,q_length,100)
        return self.out(combined)


class TokenTAE(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n = n
        self.embedding = nn.Embedding(n+3,100)
        self.decoder_embedding = nn.Embedding(n+3,100)
        self.encoder_attention = Attention()
        self.decoder_attention = Attention()
        self.cross_attention = Attention(cross=True)
        self.encoder_ff = nn.Sequential(nn.Linear(100,200),nn.GELU(),nn.Linear(200,100))
        self.decoder_ff = nn.Sequential(nn.Linear(100,200),nn.ReLU(),nn.Linear(200,100))
        self.gamma = nn.Parameter(torch.ones(100))
        self.beta = nn.Parameter(torch.zeros(100))
        self.fc_encoder = nn.Linear(100,16)
        self.lstm = nn.LSTM(100,16,batch_first=True)
        self.fc_decoder = nn.Linear(16,n+3)
        pos = torch.arange(n+2,dtype=torch.float32)[:,None]
        angles = pos*torch.exp(-math.log(10000)*torch.arange(0,100,2)/100)
        pe = torch.zeros(n+2,100)
        pe[:,0::2] = angles.sin()
        pe[:,1::2] = angles.cos()
        self.register_buffer("position",pe,persistent=False)
        for p in self.parameters():
            if p.ndim>=2:
                nn.init.xavier_uniform_(p)
        for name,p in self.named_parameters():
            if "bias" in name:
                nn.init.zeros_(p)
        for stack in (self.encoder_ff,self.decoder_ff):
            for layer in (stack[0],stack[2]):
                nn.init.normal_(layer.weight,std=math.sqrt(2/layer.in_features))
        for bias in (self.fc_encoder.bias,self.fc_decoder.bias,self.lstm.bias_ih_l0):
            radius=math.sqrt(6/(bias.numel()+1))
            nn.init.uniform_(bias,-radius,radius)

        self.embedding.weight.requires_grad_(False)

        self.lstm.bias_hh_l0.requires_grad_(False)

    def norm(self,x):

        v,mean = torch.var_mean(x,dim=-1,correction=1,keepdim=True)
        return self.gamma*((x-mean)/(v.clamp_min(1e-14).sqrt()+1e-6))+self.beta

    def packet(self,tokens,online,fixed_maximum=None):
        b,width = tokens.shape
        length=(tokens!=0).sum(1)

        highest = tokens.amax(1) if online else torch.full_like(length,fixed_maximum)
        start = (highest+1)[:,None]
        enc = torch.cat((start,tokens,torch.zeros_like(start)),1)
        enc.scatter_(1,(length+1)[:,None],(highest+2)[:,None])
        dec = torch.cat((start,tokens),1)
        target = torch.cat((tokens,torch.zeros_like(start)),1)
        target.scatter_(1,length[:,None],(highest+2)[:,None])
        return enc,dec,target,length

    def encode(self, enc, dec, length, online=False):
        x = self.embedding(enc)+self.position[:enc.size(1)]
        y = self.embedding(dec)+self.position[:dec.size(1)]
        emask = (enc!=0)[:,None,None,:]
        causal = torch.ones((dec.size(1),dec.size(1)),device=dec.device,dtype=torch.bool).tril()
        dmask = (dec!=0)[:,None,None,:] & causal
        def converged(prev, curr, valid):
            return bool(torch.all((F.cosine_similarity(prev,curr,dim=-1)>.90)|~valid))
        layers=12 if online else 4
        for i in range(layers):
            previous=x
            x=self.norm(x+self.encoder_attention(x,x,emask))
            x=self.norm(x+self.encoder_ff(x))
            x=F.dropout(x,.1,self.training)
            if online and i and converged(previous,x,enc!=0):
                break
        for i in range(layers):
            previous=y
            y=self.norm(y+self.decoder_attention(y,y,dmask))
            y=self.norm(y+self.cross_attention(y,x,emask))
            y=self.norm(y+self.decoder_ff(y))
            y=F.dropout(y,.1,self.training)
            if online and i and converged(previous,y,dec!=0):
                break
        return self.fc_encoder(y[torch.arange(len(y),device=y.device),length])

    def decode(self,z,dec):
        h = z.unsqueeze(0).contiguous()
        output,_ = self.lstm(self.decoder_embedding(dec),(h,torch.zeros_like(h)))
        return self.fc_decoder(output)

    def forward(self,tokens,fixed_maximum):
        enc,dec,target,length = self.packet(tokens,False,fixed_maximum)
        logits = self.decode(self.encode(enc,dec,length),dec)

        prob=torch.softmax(logits.float(),dim=-1).gather(-1,(target-1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
        keep=target!=0
        return -((prob+1.e-8).log()*keep).sum()/keep.sum()

    @torch.inference_mode()
    def reduce(self,tokens):
        tokens=torch.as_tensor(tokens.copy(),dtype=torch.long)[None]
        enc,dec,_,length=self.packet(tokens,True)
        z=self.encode(enc,dec,length,online=True)
        return z,dec

    @torch.inference_mode()
    def rise(self,z,dec):

        return self.decode(z,dec).argmax(-1)[0,:-1].numpy()
