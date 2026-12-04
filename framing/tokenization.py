"""Explicit paragraph-only or paragraph/title inputs for new experiments."""
from torch.utils.data import Dataset
from .metrics import encode


class ParagraphInputs(Dataset):
    def __init__(self,rows,tokenizer,max_length,use_title=False):
        self.y=encode(rows)
        self.inputs=[]
        self.original_lengths=[]
        self.truncated_count=0
        for row in rows:
            paragraph=tokenizer.encode(row['text'],add_special_tokens=False)
            self.original_lengths.append(len(paragraph))
            title=[]
            if use_title and row['title'].strip()!=row['text'].strip():
                title=tokenizer.encode(row['title'],add_special_tokens=False)[:32]
            budget=max_length-len(title)-tokenizer.num_special_tokens_to_add(pair=bool(title))
            if budget<1:
                raise ValueError('Token limit leaves no room for paragraph text')
            if len(paragraph)>budget:
                self.truncated_count+=1
                head=max(1,int(.75*budget))
                tail=budget-head
                paragraph=paragraph[:head]+(paragraph[-tail:] if tail else [])
            self.inputs.append(tokenizer.prepare_for_model(paragraph,pair_ids=title or None,
                               truncation=False,return_attention_mask=True))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self,index):
        return self.inputs[index],self.y[index]
