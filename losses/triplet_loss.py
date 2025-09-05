import math
import torch
import torch.nn.functional as F
from torch import nn
from losses.gather import GatherLayer
from torch import distributed as dist

def distance(f1, f2, mode = 'cosine'):
    if mode == 'cosine':
        return 1 - torch.matmul(f1, f2.t())
    else:
        # m, n = f1.size(0), f2.size(0)
        # xx = torch.pow(f1, 2).sum(1, keepdim=True).expand(m, n)
        # yy = torch.pow(f2, 2).sum(1, keepdim=True).expand(n, m).t()
        # dist = xx + yy
        # dist = dist + (-2 * f1 @ f2.t())
        # eps = 1e-12
        # dist = torch.where(dist > eps, torch.sqrt(dist), torch.tensor(eps, device=dist.device))
        norm_squared = torch.sum(f1**2, dim=1, keepdim=True)  # (B, 1)
        distance_matrix = norm_squared - 2 * f1@f1.t() + norm_squared.t()  # (B, B)
        distance_matrix = torch.clamp(distance_matrix, min=0.0)
        distance_matrix = torch.sqrt(distance_matrix+1e-8)  
        return distance_matrix
class TripletLoss(nn.Module):
    """ Triplet loss with hard example mining.
z`
    Reference:
        Hermans et al. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737.

    Args:
        margin (float): pre-defined margin.

    Note that we use cosine similarity, rather than Euclidean distance in the original paper.
    """
    def __init__(self, margin=0.3, config = None):
        super().__init__()
        self.m = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        self.config = config

    def forward(self, inputs, targets, *index):
        """
        Args:
            inputs: sample features (before classifier) with shape (batch_size, feat_dim)
            targets: ground truth labels with shape (batch_size)
        """
        # l2-normlize
        if self.config.tripmode == 'cosine': 
            inputs = F.normalize(inputs, p=2, dim=1)

        # gather all samples from different GPUs as gallery to compute pairwise loss.
        gallery_inputs = torch.cat(GatherLayer.apply(inputs), dim=0)
        gallery_targets = torch.cat(GatherLayer.apply(targets), dim=0)

        # compute distance
        # dist_map = 1 - torch.matmul(inputs,  gallery_inputs.t()) # values in [0, 2]
        dist_map = distance(inputs, gallery_inputs, self.config.tripmode)
        # get positive and negative masks
        targets, gallery_targets = targets.view(-1,1), gallery_targets.view(-1,1)
        mask_pos = torch.eq(targets, gallery_targets.T).float().cuda()
        mask_neg = 1 - mask_pos

        # For each anchor, find the hardest positive and negative pairs
        dist_ap, _ = torch.max((dist_map - mask_neg * 99999999.), dim=1)
        dist_an, _ = torch.min((dist_map + mask_pos * 99999999.), dim=1)

        # Compute ranking hinge loss
        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)

        return loss
    
class FATripletLoss(nn.Module):
    """ Triplet loss with hard example mining.

    Reference:
        Hermans et al. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737.

    Args:
        margin (float): pre-defined margin.

    Note that we use cosine similarity, rather than Euclidean distance in the original paper.
    """
    def __init__(self, margin=0.3, config = None):
        super().__init__()
        self.m = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        self.config = config

    def forward(self, inputs, targets, *index):
        """
        Args:
            inputs: sample features (before classifier) with shape (batch_size, feat_dim)
            targets: ground truth labels with shape (batch_size)
        """
        # l2-normlize
        if self.config.tripmode == 'cosine': 
            inputs = F.normalize(inputs, p=2, dim=1)

        # gather all samples from different GPUs as gallery to compute pairwise loss.
        gallery_inputs = torch.cat(GatherLayer.apply(inputs), dim=0)
        gallery_targets = torch.cat(GatherLayer.apply(targets), dim=0)

        # compute distance
        # dist_map = 1 - torch.matmul(inputs, gallery_inputs.t()) # values in [0, 2]
        dist_map = distance(inputs, gallery_inputs, mode = self.config.tripmode)
        # get positive and negative masks
        targets, gallery_targets = targets.view(-1,1), gallery_targets.view(-1,1)
        mask_pos = torch.eq(targets, gallery_targets.T).float().cuda()
        mask_neg = 1 - mask_pos

        # For each anchor, find the hardest positive and negative pairs
        dist_ap, _ = torch.max((dist_map - mask_neg * 99999999.), dim=1)
        dist_an, _ = torch.min((dist_map + mask_pos * 99999999.), dim=1)
         
        dist_ap = dist_ap[:dist_ap.shape[0]//2]
        dist_an = dist_an[:dist_an.shape[0]//2]
        # Compute ranking hinge loss
        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)

        return loss
    
class LearnableMarginTripletLoss(nn.Module):
    def __init__(self, initial_margin=0.0):
        super(LearnableMarginTripletLoss, self).__init__()
        # margin을 learnable parameter로 정의
        self.margin = nn.Parameter(torch.tensor(initial_margin, requires_grad=True))
    
    def forward(self, dist_ap, dist_an, y):
        
        # Triplet Loss 계산
        loss = torch.max(- y*(dist_ap - dist_an) +self.margin, torch.tensor(0))
        return loss.mean()
    
class AntiClothesTripletLoss(nn.Module):
    """ Triplet loss with hard example mining.

    Reference:
        Hermans et al. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737.

    Args:
        margin (float): pre-defined margin.

    Note that we use cosine similarity, rather than Euclidean distance in the original paper.
    """
    def __init__(self, margin=0.3, innermargin = 0.1, config = None):
        super().__init__()
        self.m = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        if config.learnablemargin:
            self.ranking_loss_clothes = LearnableMarginTripletLoss()
        else:
            self.ranking_loss_clothes = nn.MarginRankingLoss(margin = innermargin)
        self.config = config
        if config.learnableleastmargin:
            self.leastmargin = nn.Parameter(torch.tensor(0.3, requires_grad=True))

    def forward(self, inputs, targets, t_clothes, pos_mask):
        """
        Args:
            inputs: sample features (before classifier) with shape (batch_size, feat_dim)
            targets: ground truth labels with shape (batch_size)
        """
        # l2-normlize
        if self.config.tripmode == 'cosine': 
            inputs = F.normalize(inputs, p=2, dim=1)

        # gather all samples from different GPUs as gallery to compute pairwise loss.
        gallery_inputs = torch.cat(GatherLayer.apply(inputs), dim=0)
        gallery_targets = torch.cat(GatherLayer.apply(targets), dim=0)
        gallery_t_clothes = torch.cat(GatherLayer.apply(t_clothes), dim=0)

        # compute distance
        # dist_map = 1 - torch.matmul(inputs, gallery_inputs.t()) # values in [0, 2] big -> far, small -> near
        dist_map = distance(inputs, gallery_inputs, self.config.tripmode) # values in [0, 2] big -> far, small -> near
        
        # get positive and negative masks
        targets, gallery_targets = targets.view(-1,1), gallery_targets.view(-1,1)
        mask_pos = torch.eq(targets, gallery_targets.T).float().cuda()
        mask_neg = 1 - mask_pos

        t_clothes, gallery_t_clothes = t_clothes.view(-1,1), gallery_t_clothes.view(-1,1)
        mask_clothes_pos = torch.eq(t_clothes, gallery_t_clothes.t()).float().cuda()
        mask_clothes_neg = 1-mask_clothes_pos
        # For each anchor, find the hardest positive and negative pairs
        dist_ap, _ = torch.max((dist_map - mask_neg * 99999999.), dim=1)
        dist_an, _ = torch.min((dist_map + mask_pos * 99999999.), dim=1)
        
        dist_ap_clothes, _ = torch.max((dist_map - mask_neg * 99999999. - mask_clothes_neg * 99999999.), dim=1)

        # # close
        # dist_an_clothes, _ = torch.min((dist + mask_neg * 99999999. + mask_clothes_pos * 99999999.), dim=1)
        # dist_ap_clothes = dist_ap_clothes[dist_an_clothes<1000]
        # dist_an_clothes = dist_an_clothes[dist_an_clothes<1000]

        if 'near' in self.config.lossmode:
            # close_k
            k=self.config.nearnum

            if self.config.lossmode == 'nearpercl':
                masked_dist = dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.
                ##same id diff clothes
                mask_sidc = torch.logical_and(mask_pos, mask_clothes_neg)
                dist_ap_list = []
                dist_an_list = []
                for i, d in enumerate(masked_dist):
                    diff_clothes_ids = t_clothes[mask_sidc[i]].unique()
                    for cids in diff_clothes_ids:
                        mask_cl = (t_clothes.view(-1) != cids).float().cuda()
                        dist_an_clothes_k_i, _ = torch.topk(d + mask_cl*99999999, k, dim=0, largest = False)
                        dist_an_list.append(dist_an_clothes_k_i)
                        dist_ap_list.append(dist_ap_clothes[i])
                if dist_an_list == []:
                    dist_an_clothes_k, _ = torch.topk((dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.), k, dim=1, largest = False)
                else:
                    dist_an_clothes_k = torch.stack(dist_an_list)
                    dist_ap_clothes = torch.stack(dist_ap_list)
            else:
                dist_an_clothes_k, _ = torch.topk((dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.), k, dim=1, largest = False) # 같은사람 다른 옷 중에 가장 작은거(가까운거) 고르기
                # dist_an_clothes_k, _ = torch.topk((dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.), k, dim=1, largest = False) ## 다른 사람 과 같은 옷 중 가장 작은것(가까운것 고르기) ## 그냥 ㄱ매ㅡㅅ_ㅏㅣ=ㅣㅐ
                # dist_an_clothes_k, _ = torch.topk((dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.), k, dim=1, largest = True) ## 같은사람 다른 옷 중에 가장 큰거(먼거) 고르기 distmap: 0~2  다른 옷 가장 가까운거 골라야함 largest = False 
            dist_ap_clothes = dist_ap_clothes[:, None].repeat(1, k)

            dist_ap_clothes = dist_ap_clothes[dist_an_clothes_k<1000]
            dist_an_clothes = dist_an_clothes_k[dist_an_clothes_k<1000]


        elif self.config.lossmode == 'far':
            #far
            dist_an_clothes, _ = torch.max((dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.), dim=1)
            dist_ap_clothes = dist_ap_clothes[dist_an_clothes>-1000]
            dist_an_clothes = dist_an_clothes[dist_an_clothes>-1000]
        elif self.config.lossmode == 'avg':
            #avg
            masked_dist = dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.
            mask = masked_dist > -1000
            masked_tensor = masked_dist * mask
            valid_sum = torch.sum(masked_tensor, dim=1)  # Sum of valid elements for each row
            valid_count = torch.sum(mask, dim=1)        # Count of valid elements for each row
            valid_mask = valid_count>0
            valid_sum = valid_sum[valid_mask]
            valid_count = valid_count[valid_mask]

            dist_an_clothes = valid_sum / valid_count  # Mean along t-axis
            dist_ap_clothes = dist_ap_clothes[valid_mask]
        

        if self.config.actexp:
            dist_an_clothes = dist_an_clothes[dist_ap_clothes>0.0001]
            dist_ap_clothes = dist_ap_clothes[dist_ap_clothes>0.0001]
        
        # Compute ranking hinge loss
        y = torch.ones_like(dist_an)
        y_clothes = torch.ones_like(dist_an_clothes)
        trip = self.ranking_loss(dist_an, dist_ap, y)
        if self.config.fixap:
            actrip = self.ranking_loss_clothes(dist_ap_clothes.detach(), dist_an_clothes, y_clothes)
        elif self.config.fixan:
            actrip = self.ranking_loss_clothes(dist_ap_clothes, dist_an_clothes.detach(), y_clothes)
        else:
            actrip = self.ranking_loss_clothes(dist_ap_clothes, dist_an_clothes, y_clothes)
        # print(loss)
        loss = self.config.LOSS.PAIR_LOSS_WEIGHT * trip + self.config.LOSS.ACTRIP_LOSS_WEIGHT * actrip
        # loss = self.ranking_loss_clothes(dist_ap_clothes, dist_an_clothes, y_clothes)
        
        if self.config.leastmarginap>-10. or self.config.learnableleastmargin:
            #sameid same clothes least margin 0.1
            dia = torch.eye(dist_map.shape[0], dtype = dist_map.dtype).cuda()
            rank = dist.get_rank()
            # dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] = dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] + dia*99999999.
            dist_ap_nearset_clothes, _ = torch.min((dist_map + mask_neg * 99999999. + mask_clothes_neg * 99999999.+ dia*99999999.), dim=1)
            dist_ap_nearset_clothes = dist_ap_nearset_clothes[dist_ap_nearset_clothes<1000]
            # loss = loss + torch.max(dist_ap_nearset_clothes - self.config.leastmargin, torch.tensor(0)).mean()
            if self.config.learnableleastmargin:
                loss = loss + torch.max(self.leastmargin - dist_ap_nearset_clothes, torch.tensor(0)).mean()
            else:
                loss = loss + torch.max(self.config.leastmarginap - dist_ap_nearset_clothes, torch.tensor(0)).mean()
        if self.config.leastmarginan>-10. or self.config.maxmargin>-10.:
            #sameid same clothes least margin 0.1
            # dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] = dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] + dia*99999999.
            dist_an_nearset_clothes, _ = torch.min((dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.), dim=1)
            dist_an_nearset_clothes = dist_an_nearset_clothes[dist_an_nearset_clothes<1000]
            # loss = loss + torch.max(dist_ap_nearset_clothes - self.config.leastmargin, torch.tensor(0)).mean()

            if self.config.leastmarginan>-10.:
                loss = loss + torch.max(self.config.leastmarginan - dist_an_nearset_clothes, torch.tensor(0)).mean()
            
            if self.config.maxmargin>-10.:
                loss = loss + torch.max(dist_an_nearset_clothes - self.config.maxmargin, torch.tensor(0)).mean()
        if self.config.leastmargin>-10.:
            #sameid same clothes least margin 0.1
            # dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] = dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] + dia*99999999.
            dia = torch.eye(dist_map.shape[0], dtype = dist_map.dtype).cuda()
            dist_an_nearset_clothes, _ = torch.min((dist_map + mask_neg * 99999999. +dia * 99999999.), dim=1)
            dist_an_nearset_clothes = dist_an_nearset_clothes[dist_an_nearset_clothes<1000]
            # loss = loss + torch.max(dist_ap_nearset_clothes - self.config.leastmargin, torch.tensor(0)).mean()

            loss = loss + torch.max(self.config.leastmargin - dist_an_nearset_clothes, torch.tensor(0)).mean()
        
            if self.config.get_nums:
                num = (dist_an_clothes - dist_ap_clothes + 0.1 > 0 ).sum()
                num1 =  (self.config.leastmargin - dist_an_nearset_clothes > 0).sum()
                num2 =  (self.config.leastmargin - dist_an_nearset_clothes > 0).sum()
                return {'loss':loss, 'trip':trip, 'actrip':actrip}, (num, num1, num2)
        
        if self.config.get_nums:
            num = (dist_an_clothes - dist_ap_clothes + 0.1 > 0 ).sum()
            if self.config.leastmarginap>-10.:
                num1 =  (self.config.leastmarginap - dist_ap_nearset_clothes > 0).sum()
            else:
                num1 = torch.tensor([0]).sum()
            if self.config.leastmarginan>-10.:
                num2 =  (self.config.leastmarginan - dist_an_nearset_clothes > 0).sum()
            else:
                num2 = torch.tensor([0]).sum()
            return {'loss':loss, 'trip':trip, 'actrip':actrip}, (num, num1, num2)
        return {'loss':loss+1, 'trip':trip, 'actrip':actrip}

class GlobalAntiClothesTripletLoss(nn.Module):
    """ Triplet loss with hard example mining.

    Reference:
        Hermans et al. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737.

    Args:
        margin (float): pre-defined margin.

    Note that we use cosine similarity, rather than Euclidean distance in the original paper.
    """
    def __init__(self, margin=0.3, innermargin = 0.1, config = None):
        super().__init__()
        self.m = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)
        if config.learnablemargin:
            self.ranking_loss_clothes = LearnableMarginTripletLoss()
        else:
            self.ranking_loss_clothes = nn.MarginRankingLoss(margin = innermargin)
        self.config = config
        if config.learnableleastmargin:
            self.leastmargin = nn.Parameter(torch.tensor(0.3, requires_grad=True))

    def forward(self, inputs, hp_inputs, hn_inputs, targets, t_clothes, pos_mask):
        """
        Args:
            inputs: sample features (before classifier) with shape (batch_size, feat_dim)
            targets: ground truth labels with shape (batch_size)
        """
        # l2-normlize
        if self.config.tripmode == 'cosine': 
            inputs = F.normalize(inputs, p=2, dim=1)

        # gather all samples from different GPUs as gallery to compute pairwise loss.
        gallery_inputs = torch.cat(GatherLayer.apply(inputs), dim=0)
        gallery_targets = torch.cat(GatherLayer.apply(targets), dim=0)
        gallery_t_clothes = torch.cat(GatherLayer.apply(t_clothes), dim=0)

        # compute distance
        # dist_map = 1 - torch.matmul(inputs, gallery_inputs.t()) # values in [0, 2] big -> far, small -> near
        dist_map = distance(inputs, gallery_inputs, self.config.tripmode) # values in [0, 2] big -> far, small -> near
        hp_dist_map = distance(inputs, hp_inputs, self.config.tripmode) # values in [0, 2] big -> far, small -> near
        hn_dist_map = distance(inputs, hn_inputs, self.config.tripmode) # values in [0, 2] big -> far, small -> near
        
        # get positive and negative masks
        targets, gallery_targets = targets.view(-1,1), gallery_targets.view(-1,1)
        mask_pos = torch.eq(targets, gallery_targets.T).float().cuda()
        mask_neg = 1 - mask_pos

        t_clothes, gallery_t_clothes = t_clothes.view(-1,1), gallery_t_clothes.view(-1,1)
        mask_clothes_pos = torch.eq(t_clothes, gallery_t_clothes.t()).float().cuda()
        mask_clothes_neg = 1-mask_clothes_pos
        # For each anchor, find the hardest positive and negative pairs
        dist_ap, _ = torch.max((dist_map - mask_neg * 99999999.), dim=1)
        dist_an, _ = torch.min((dist_map + mask_pos * 99999999.), dim=1)
        
        dist_ap_clothes, _ = torch.max((dist_map - mask_neg * 99999999. - mask_clothes_neg * 99999999.), dim=1)

        # # close
        # dist_an_clothes, _ = torch.min((dist + mask_neg * 99999999. + mask_clothes_pos * 99999999.), dim=1)
        # dist_ap_clothes = dist_ap_clothes[dist_an_clothes<1000]
        # dist_an_clothes = dist_an_clothes[dist_an_clothes<1000]

        if 'near' in self.config.lossmode:
            # close_k
            k=self.config.nearnum

            if self.config.lossmode == 'nearpercl':
                masked_dist = dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.
                ##same id diff clothes
                mask_sidc = torch.logical_and(mask_pos, mask_clothes_neg)
                dist_ap_list = []
                dist_an_list = []
                for i, d in enumerate(masked_dist):
                    diff_clothes_ids = t_clothes[mask_sidc[i]].unique()
                    for cids in diff_clothes_ids:
                        mask_cl = (t_clothes.view(-1) != cids).float().cuda()
                        dist_an_clothes_k_i, _ = torch.topk(d + mask_cl*99999999, k, dim=0, largest = False)
                        dist_an_list.append(dist_an_clothes_k_i)
                        dist_ap_list.append(dist_ap_clothes[i])
                if dist_an_list == []:
                    dist_an_clothes_k, _ = torch.topk((dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.), k, dim=1, largest = False)
                else:
                    dist_an_clothes_k = torch.stack(dist_an_list)
                    dist_ap_clothes = torch.stack(dist_ap_list)
            else:
                dist_an_clothes_k, _ = torch.topk((dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.), k, dim=1, largest = False) # 같은사람 다른 옷 중에 가장 작은거(가까운거) 고르기
                # dist_an_clothes_k, _ = torch.topk((dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.), k, dim=1, largest = False) ## 다른 사람 과 같은 옷 중 가장 작은것(가까운것 고르기) ## 그냥 ㄱ매ㅡㅅ_ㅏㅣ=ㅣㅐ
                # dist_an_clothes_k, _ = torch.topk((dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.), k, dim=1, largest = True) ## 같은사람 다른 옷 중에 가장 큰거(먼거) 고르기 distmap: 0~2  다른 옷 가장 가까운거 골라야함 largest = False 
            dist_ap_clothes = dist_ap_clothes[:, None].repeat(1, k)

            dist_ap_clothes = dist_ap_clothes[dist_an_clothes_k<1000]
            dist_an_clothes = dist_an_clothes_k[dist_an_clothes_k<1000]
        elif self.config.lossmode == 'far':
            #far
            dist_an_clothes, _ = torch.max((dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.), dim=1)
            dist_ap_clothes = dist_ap_clothes[dist_an_clothes>-1000]
            dist_an_clothes = dist_an_clothes[dist_an_clothes>-1000]
        elif self.config.lossmode == 'avg':
            #avg
            masked_dist = dist_map - mask_neg * 99999999. - mask_clothes_pos * 99999999.
            mask = masked_dist > -1000
            masked_tensor = masked_dist * mask
            valid_sum = torch.sum(masked_tensor, dim=1)  # Sum of valid elements for each row
            valid_count = torch.sum(mask, dim=1)        # Count of valid elements for each row
            valid_mask = valid_count>0
            valid_sum = valid_sum[valid_mask]
            valid_count = valid_count[valid_mask]

            dist_an_clothes = valid_sum / valid_count  # Mean along t-axis
            dist_ap_clothes = dist_ap_clothes[valid_mask]
        
        
        
        # Compute ranking hinge loss
        y = torch.ones_like(dist_an)
        y_clothes = torch.ones_like(dist_an_clothes)
        trip = self.ranking_loss(dist_an, dist_ap, y)
        if self.config.fixap:
            actrip = self.ranking_loss_clothes(dist_ap_clothes.detach(), dist_an_clothes, y_clothes)
        elif self.config.fixan:
            actrip = self.ranking_loss_clothes(dist_ap_clothes, dist_an_clothes.detach(), y_clothes)
        else:
            actrip = self.ranking_loss_clothes(dist_ap_clothes, dist_an_clothes, y_clothes)
            actrip += self.ranking_loss_clothes(hp_dist_map.diag(), hn_dist_map.diag(), torch.ones_like(hn_dist_map.diag()))
        # print(loss)
        loss = self.config.LOSS.PAIR_LOSS_WEIGHT * trip + self.config.LOSS.ACTRIP_LOSS_WEIGHT * actrip
        # loss = self.ranking_loss_clothes(dist_ap_clothes, dist_an_clothes, y_clothes)
        
        if self.config.leastmargin>-10. or self.config.learnableleastmargin:
            #sameid same clothes least margin 0.1
            dia = torch.eye(dist_map.shape[0], dtype = dist_map.dtype).cuda()
            rank = dist.get_rank()
            # dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] = dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] + dia*99999999.
            dist_ap_nearset_clothes, _ = torch.min((dist_map + mask_neg * 99999999. + mask_clothes_neg * 99999999.+ dia*99999999.), dim=1)
            dist_ap_nearset_clothes = dist_ap_nearset_clothes[dist_ap_nearset_clothes<1000]
            # loss = loss + torch.max(dist_ap_nearset_clothes - self.config.leastmargin, torch.tensor(0)).mean()
            if self.config.learnableleastmargin:
                loss = loss + torch.max(self.leastmargin - dist_ap_nearset_clothes, torch.tensor(0)).mean()
            else:
                loss = loss + torch.max(self.config.leastmargin - dist_ap_nearset_clothes, torch.tensor(0)).mean()

        if self.config.leastmarginan>-10. or self.config.maxmargin>-10.:
            #sameid same clothes least margin 0.1
            # dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] = dist_map[:, rank * dist_map.shape[0]:(rank+1)*dist_map.shape[0]] + dia*99999999.
            dist_an_nearset_clothes, _ = torch.min((dist_map + mask_neg * 99999999. + mask_clothes_pos * 99999999.), dim=1)
            dist_an_nearset_clothes = dist_an_nearset_clothes[dist_an_nearset_clothes<1000]
            # loss = loss + torch.max(dist_ap_nearset_clothes - self.config.leastmargin, torch.tensor(0)).mean()

            if self.config.leastmarginan>-10.:
                loss = loss + torch.max(self.config.leastmarginan - dist_an_nearset_clothes, torch.tensor(0)).mean()
            
            if self.config.maxmargin>-10.:
                loss = loss + torch.max(dist_an_nearset_clothes - self.config.maxmargin, torch.tensor(0)).mean()


        return {'loss':loss, 'trip':trip, 'actrip':actrip}


class ClothTripletLoss(nn.Module):
    """ Triplet loss with hard example mining.

    Reference:
        Hermans et al. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737.

    Args:
        margin (float): pre-defined margin.

    Note that we use cosine similarity, rather than Euclidean distance in the original paper.
    """
    def __init__(self, margin=0.3):
        super().__init__()
        self.m = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, id_targets, cloth_targets):
        """
        Args:
            inputs: sample features (before classifier) with shape (batch_size, feat_dim)
            id_targets: ground truth labels with shape (batch_size)
            clothes_targets: ground truth labels with shape (batch_size)
        """
        # l2-normlize
        inputs = F.normalize(inputs, p=2, dim=1)

        # gather all samples from different GPUs as gallery to compute pairwise loss.
        gallery_inputs = torch.cat(GatherLayer.apply(inputs), dim=0)
        gallery_id_targets = torch.cat(GatherLayer.apply(id_targets), dim=0)
        gallery_cloth_targets = torch.cat(GatherLayer.apply(cloth_targets), dim=0)
        
        inputs_o = inputs[cloth_targets != -1] # only select samples before shuffle
        # compute distance
        dist_map = 1 - torch.matmul(inputs_o, gallery_inputs.t()) # values in [0, 2]

        # get positive and negative masks
        id_targets_o, gallery_id_targets = id_targets[cloth_targets != -1].view(-1,1), gallery_id_targets.view(-1,1)
        cloth_targets_o, gallery_cloth_targets = cloth_targets[cloth_targets != -1].view(-1,1), gallery_cloth_targets.view(-1,1)
        mask_pos1 = torch.eq(id_targets_o, gallery_id_targets.T)
        mask_pos2 = torch.eq(cloth_targets_o, gallery_cloth_targets.T)
        mask_pos = mask_pos2.float().cuda()
        mask_neg = (mask_pos1 ^ mask_pos2).float().cuda()
        mask_neg1 = mask_pos1 ^ mask_pos2
        mask_neg1[:,gallery_cloth_targets.squeeze() == -1] = False # only preserve id before shuffle
        mask_neg1 = mask_neg1.float().cuda()
        mask_neg2 = mask_pos1 ^ mask_pos2
        mask_neg2[:,gallery_cloth_targets.squeeze() != -1] = False # only preserve id after shuffle
        mask_neg2 = mask_neg2.float().cuda()

        # For each anchor, find the hardest positive and negative pairs
        dist_ap, _ = torch.max((dist_map - (1 - mask_pos) * 99999999.), dim=1)
        dist_an, _ = torch.min((dist_map + (1 - mask_neg) * 99999999.), dim=1)
        dist_an1, _ = torch.min((dist_map + (1 - mask_neg1) * 99999999.), dim=1)
        dist_an2, _ = torch.min((dist_map + (1 - mask_neg2) * 99999999.), dim=1)

        # Compute ranking hinge loss
        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)
        loss1 = self.ranking_loss(dist_an1, dist_ap, y)
        loss2 = self.ranking_loss(dist_an2, dist_ap, y)
        loss = loss1 + loss2

        return loss