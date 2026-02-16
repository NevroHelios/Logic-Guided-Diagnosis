import torch
from torch import nn
import pandas as pd
from typing import Tuple, Literal
from mlxtend.frequent_patterns import fpgrowth, association_rules

def compute_latent(model: nn.Module, data_loader: torch.utils.data.DataLoader) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """returns the latent representations, labels, and thresholds for the given model and data loader"""
    data_latents = []
    data_labels = []
    train_loader_iter = iter(data_loader)
    model.eval()
    with torch.no_grad():
        for features, labels in train_loader_iter:
            _, latents = model(features, return_latent=True)
            # print(latents.shape, labels.shape)
            data_latents.append(latents)
            data_labels.append(labels)
    data_latents = torch.cat(data_latents, dim=0)
    data_labels = torch.cat(data_labels, dim=0)
    thresholds = torch.quantile(data_latents, 0.75, dim=0)
    return data_latents, data_labels, thresholds


def compute_rules(latents: torch.Tensor, 
                  data_labels: torch.Tensor, 
                  thresholds: torch.Tensor,
                  method:Literal['fpgrowth', 'apiriori'] = 'fpgrowth') -> pd.DataFrame:
    """return the association rules for the given latents, labels, and thresholds using the specified method"""
    binary_predictions = (latents > thresholds).int()
    df = pd.DataFrame(binary_predictions.numpy(), columns=[f'latent_{i}' for i in range(binary_predictions.shape[1])])
    df['Heart Disease'] = data_labels.numpy()
    if method == 'apiriori':
        from mlxtend.frequent_patterns import apriori
        frequent_itemsets = apriori(
            df,
            min_support=0.05,
            use_colnames=True,
            max_len=3
        )
    elif method == 'fpgrowth':
        from mlxtend.frequent_patterns import fpgrowth
        frequent_itemsets = fpgrowth(
            df,
            min_support=0.05,
            use_colnames=True,
            max_len=3
        )
    else:
        raise ValueError("Invalid method. Choose 'fpgrowth' or 'apiriori'.")

    rules = association_rules(frequent_itemsets,
                            metric="confidence",
                            min_threshold=0.7)
    rules = rules[rules['consequents'] == {'Heart Disease'}].sort_values(by='confidence', ascending=False)
    return rules