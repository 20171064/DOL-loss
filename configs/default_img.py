import os
import yaml
from yacs.config import CfgNode as CN


_C = CN()
# -----------------------------------------------------------------------------
# Data settings
# -----------------------------------------------------------------------------
_C.DATA = CN()
# Root path for dataset directory
_C.DATA.ROOT = '/public/zhaojiahe/datasets'
# Dataset for evaluation
_C.DATA.DATASET = 'ltcc'
# Workers for dataloader
_C.DATA.NUM_WORKERS = 4
# Height of input image
_C.DATA.HEIGHT = 384
# Width of input image
_C.DATA.WIDTH = 192
# Batch size for training
_C.DATA.TRAIN_BATCH = 32
# Batch size for testing
_C.DATA.TEST_BATCH = 128
# The number of instances per identity for training sampler
_C.DATA.NUM_INSTANCES = 8
# -----------------------------------------------------------------------------
# Augmentation settings
# -----------------------------------------------------------------------------
_C.AUG = CN()
# Random crop prob
_C.AUG.RC_PROB = 0.5
# Random erase prob
_C.AUG.RE_PROB = 0.5
# Random flip prob
_C.AUG.RF_PROB = 0.5
# Random clothes erase prob
_C.AUG.RCE_PROB = 0.0
# Random clothes erase prob
_C.AUG.RCEB_PROB = 0.0
# Random clothes erase prob
_C.AUG.RCEE_PROB = 0.0
# Using pixel sampling for training
_C.AUG.PIXEL_SAMPLING = False
# -----------------------------------------------------------------------------
# Model settings
# -----------------------------------------------------------------------------
_C.MODEL = CN()
# Model name
_C.MODEL.NAME = 'resnet50'
# The stride for laery4 in resnet
_C.MODEL.RES4_STRIDE = 1
# feature dim
_C.MODEL.FEATURE_DIM = 4096
# cross-attention dim
_C.MODEL.CA_DIM = 2048
# Model path for resuming
_C.MODEL.RESUME = ''
# Global pooling after the backbone
_C.MODEL.POOLING = CN()
# Choose in ['avg', 'max', 'gem', 'maxavg']
_C.MODEL.POOLING.NAME = 'maxavg'
# Initialized power for GeM pooling
_C.MODEL.POOLING.P = 3
# Mixup layer number in models
_C.MODEL.ERASE_LAYER = 'none'
# Preserve original feature (before shuffling)
_C.MODEL.USE_OLD_FEATURE = True
# Perform patch shuffle
_C.MODEL.PATCH_SHUFFLE = True
# Use cross-attention feature decouple
_C.MODEL.DECOUPLE = True
# Number of decoupling blocks
_C.MODEL.NUM_DECOUPLE_BLOCKS = 2
# Use mask feature to guide feature decouple
_C.MODEL.SIM = False
# Use prompt tuning
_C.MODEL.USE_PROMPT = False
# Use Reliability Prediction
_C.MODEL.RELIABILITY = False
# Times of Semantic Augmentation
_C.MODEL.AUG_TIMES = 10
# Use clothes-change variance
_C.MODEL.USE_CLO_VAR = False
_C.MODEL.CROSSATTN = False
_C.MODEL.BEFORESOFTMAX = False
_C.MODEL.DIFFPROJ = False
_C.MODEL.RESIDUAL = False
# -----------------------------------------------------------------------------
# Losses for training 
# -----------------------------------------------------------------------------
_C.LOSS = CN()
# Classification loss
_C.LOSS.CLA_LOSS = 'crossentropylabelsmooth'
# Clothes classification loss
_C.LOSS.CLOTHES_CLA_LOSS = 'crossentropy'
# Scale for classification loss
_C.LOSS.CLA_S = 16.
# Margin for classification loss
_C.LOSS.CLA_M = 0.
# Scale(weight) for classification loss
_C.LOSS.CLA_LOSS_WEIGHT = 1.0
# Pairwise loss
_C.LOSS.PAIR_LOSS = 'triplet'
# The weight for pairwise loss
_C.LOSS.PAIR_LOSS_WEIGHT = 1.0
_C.LOSS.ACTRIP_LOSS_WEIGHT = 1.0
# Scale for pairwise loss
_C.LOSS.PAIR_S = 16.
# Margin for pairwise loss
_C.LOSS.PAIR_M = 0.3
_C.LOSS.PAIR_IM = 0.0
# Clothes-based adversarial loss
_C.LOSS.CAL = 'cal'
# Epsilon for clothes-based adversarial loss
_C.LOSS.EPSILON = 0.1
# Momentum for clothes-based adversarial loss with memory bank
_C.LOSS.MOMENTUM = 0.
# Scale for mixup loss
_C.LOSS.MIXUP_LOSS_WEIGHT = 0.0
# Scale for id loss
_C.LOSS.ID_LOSS_WEIGHT = 0.5
# Scale for clothes loss
_C.LOSS.CLO_LOSS_WEIGHT = 0.5
# Scale for orthogonal loss
_C.LOSS.ORTHO_LOSS_WEIGHT = 0.0
# Scale for similarity constraint loss
_C.LOSS.SIM_LOSS_WEIGHT = 0.0
# Scale for augmented samples in reliability loss
_C.LOSS.REL_AUG_WEIGHT = 1.0
# Scale for feature uncertainty loss in reliability loss
_C.LOSS.REL_FU_WEIGHT = 0.3
_C.LOSS.CROSSLOSS = False
_C.LOSS.USE_LC = False
# -----------------------------------------------------------------------------
# Training settings
# -----------------------------------------------------------------------------
_C.TRAIN = CN()
_C.TRAIN.START_EPOCH = 0
_C.TRAIN.MAX_EPOCH = 60
# Start epoch for clothes classification
_C.TRAIN.START_EPOCH_CC = 25
# Start epoch for adversarial training
_C.TRAIN.START_EPOCH_ADV = 25
# Optimizer
_C.TRAIN.OPTIMIZER = CN()
_C.TRAIN.OPTIMIZER.NAME = 'adam'
# Learning rate
_C.TRAIN.OPTIMIZER.LR = 0.00035
_C.TRAIN.OPTIMIZER.WEIGHT_DECAY = 5e-4
# LR scheduler
_C.TRAIN.LR_SCHEDULER = CN()
# Scheduler
_C.TRAIN.LR_SCHEDULER.NAME = 'none'
# Warmup epochs
_C.TRAIN.LR_SCHEDULER.WARMUP_EPOCH = 5
# Stepsize to decay learning rate
_C.TRAIN.LR_SCHEDULER.STEPSIZE = [20, 40]
# LR decay rate, used in StepLRScheduler
_C.TRAIN.LR_SCHEDULER.DECAY_RATE = 0.1
# Using amp for training
_C.TRAIN.AMP = False
_C.TRAIN.SELFATTN = False
_C.TRAIN.POSNEGSELFATTN = False
# -----------------------------------------------------------------------------
# Testing settings
# -----------------------------------------------------------------------------
_C.TEST = CN()
# Perform evaluation after every N epochs (set to -1 to test after training)
_C.TEST.EVAL_STEP = 1
# Start to evaluate after specific epoch
_C.TEST.START_EVAL = 20
# Do visualize
_C.TEST.VISUALIZE = False
_C.TEST.TSNE = False
_C.TEST.ACTIVATION = False
_C.TEST.COUNTMAP = False
# Do t-SNE analysis for a given ID, -1 for not doing
# _C.TEST.TSNE = -1
# Layer to perform CAM
_C.TEST.CAM_LAYER = 'layer4'
# Re-ranking type
_C.TEST.RERANKING = 0 # 1 for k-reciprocal, 2 for GNN, 0 for no reranking
# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
# Fixed random seed, overwritten by command line argument
_C.SEED = 1
# Perform evaluation only
_C.EVAL_MODE = False
# GPU device ids for CUDA_VISIBLE_DEVICES
_C.GPU = '0'
# Path to output folder, overwritten by command line argument
_C.OUTPUT = '/public/zhaojiahe/results/ccreid/logs'
# Tag of experiment, overwritten by command line argument
_C.TAG = 'res50'
_C.image_cross = ''
_C.image_cross_mode = 'cyy'
_C.nokc = False
_C.cross_trip = False
_C.testmode = None
_C.noclid = None
_C.befpool = None
_C.noweight_normalize = ''
_C.normfc = None
_C.start_epoch_ic = 0
_C.noattnfc = 0
_C.concat = False
_C.lossmode = "near"
_C.leastmarginap = -11.0
_C.leastmargin = -11.0
_C.maxmargin = -11.0
_C.leastmarginan = -11.0
_C.nearnum = 1
_C.learnablemargin = False
_C.learnableleastmargin = False
_C.actriplet = False
_C.feature_aug_ids = False
_C.feature_aug_clothes = False
_C.feature_aug_temp = 1.
_C.fatrip = True
_C.bnneck = False
_C.tripmode = 'cosine'
_C.getsam = False
_C.topk = None
_C.top = False
_C.reverse_eval = False
_C.notrainbn = 0
_C.fixap = False
_C.fixan = False
_C.onetest = False
_C.batchglobal = False
_C.batchgradient = False
_C.get_nums = False
_C.actexp = False
_C.dual = False
_C.resume2 = False

def update_config(config, args):
    config.defrost()
    config.merge_from_file(args.cfg)

    # merge from specific arguments
    if args.height:
        config.DATA.HEIGHT = args.height
    if args.width:
        config.DATA.WIDTH = args.width
    if args.pooling:
        config.MODEL.POOLING.NAME = args.pooling
    if args.patch_shuffle:
        config.MODEL.PATCH_SHUFFLE = True
    if args.use_old:
        config.MODEL.USE_OLD_FEATURE = True
    if args.decouple:
        config.MODEL.DECOUPLE = True

    if args.root:
        config.DATA.ROOT = args.root
    if args.output:
        config.OUTPUT = args.output
    if args.seed:
        config.SEED = args.seed

    if args.resume:
        config.MODEL.RESUME = args.resume
    if args.crossattn:
        config.MODEL.CROSSATTN = True
    if args.bef_sm:
        config.MODEL.BEFORESOFTMAX = True
    if args.diffproj:
        config.MODEL.DIFFPROJ = True
    if args.residual:
        config.MODEL.RESIDUAL = True
    if args.eval:
        config.EVAL_MODE = True
        config.AUG.RC_PROB = 0.0
        config.AUG.RE_PROB = 0.0
        config.AUG.RF_PROB = 0.0

    if args.tag:
        config.TAG = args.tag

    if args.dataset:
        config.DATA.DATASET = args.dataset
    if args.batch:
        config.DATA.TRAIN_BATCH = args.batch
    if args.gpu:
        config.GPU = args.gpu
    if args.amp:
        config.TRAIN.AMP = True
    if args.selfattn:
        config.TRAIN.SELFATTN = True
    if args.pnselfattn:
        config.TRAIN.POSNEGSELFATTN = True
    if args.befpool:
        config.befpool = True
    if args.cosface:
        config.LOSS.CLOTHES_CLA_LOSS = 'cosface'
    # for comparative study

    if args.maxepoch:
        config.TRAIN.MAX_EPOCH = args.maxepoch
    if args.evalstep:
        config.TEST.EVAL_STEP = args.evalstep
    if args.actexp:
        config.actexp = True
    if args.batchgradient:
        config.batchgradient = True
    if args.batchglobal:
        config.batchglobal = True
    if args.onetest:
        config.onetest = True
    if args.fixap:
        config.fixap = True
    if args.fixan:
        config.fixan = True
    if args.notrainbn:
        config.notrainbn = args.notrainbn
    if args.topk:
        config.topk = args.topk
    if args.top:
        config.top = True
    if args.startcc:
        config.TRAIN.START_EPOCH_CC = args.startcc
    if args.getsam:
        config.getsam = True
    if args.tripmode:
        config.tripmode = args.tripmode
    if args.bnneck:
        config.bnneck = True
    if args.nofatrip:
        config.fatrip = False
    if args.feature_aug_temp:
        config.feature_aug_temp = args.feature_aug_temp
    if args.feature_aug_ids:
        config.feature_aug_ids = args.feature_aug_ids
    if args.feature_aug_clothes:
        config.feature_aug_clothes = args.feature_aug_clothes
    if args.id_weight:
        config.LOSS.ID_LOSS_WEIGHT = args.id_weight
    if args.clo_weight:
        config.LOSS.CLO_LOSS_WEIGHT = args.clo_weight
    if args.cross:
        config.LOSS.CROSSLOSS = True
    if args.uselc:
        config.LOSS.USE_LC = True
    if args.tsne:
        config.TEST.TSNE = True
        config.EVAL_MODE = True
    if args.actmap:
        config.TEST.ACTIVATION = True
        config.EVAL_MODE = True
    if args.image_cross:
        config.image_cross = args.image_cross 
    if args.icm:
        config.image_cross_mode = args.icm 
    if args.nokc:
        config.nokc = args.nokc 
    if args.cross_trip:
        config.cross_trip = args.cross_trip 

    if args.dual:
        config.dual = True
    if args.resume2:
        config.resume2 = args.resume2
    if args.get_nums:
        config.get_nums = True
    if args.reverse_eval:
        config.reverse_eval = True
    if args.noeraze:
        config.AUG.RE_PROB = 0.0
    if args.actriplet:
        config.actriplet = True
    if args.nocrop:
        config.AUG.RC_PROB = 0.0
    if args.noaug:
        config.AUG.RC_PROB = 0.0
        config.AUG.RE_PROB = 0.0
    if args.testmode:
        config.testmode = args.testmode
    if args.nocrosslid:
        config.noclid = args.nocrosslid
    if args.noweight_normalize:
        config.noweight_normalize = args.noweight_normalize
    if args.normfc:
        config.normfc = True
    if args.countmap:
        config.TEST.COUNTMAP = True
        config.befpool = True
    if args.concat:
        config.concat = True
        config.MODEL.FEATURE_DIM = 2*config.MODEL.FEATURE_DIM
    if args.noattnfc:
        config.noattnfc = True
    if args.start_epoch_ic:
        config.start_epoch_ic = args.start_epoch_ic
    if args.lossmode:
        config.lossmode = args.lossmode
    if args.innermargin:
        config.LOSS.PAIR_IM = args.innermargin
    if args.leastmargin:
        config.leastmargin = args.leastmargin
    if args.leastmarginap:
        config.leastmarginap = args.leastmarginap
    if args.leastmarginan:
        config.leastmarginan = args.leastmarginan
    if args.maxmargin:
        config.maxmargin = args.maxmargin
        # config.LOSS.PAIR_LOSS = 'anticlothestriplet'
    if args.nearnum:
        config.nearnum = args.nearnum
    if args.learnablemargin:
        config.learnablemargin = args.learnablemargin
    if args.learnableleastmargin:
        config.learnableleastmargin = args.learnableleastmargin
    if args.starteval:
        config.TEST.START_EVAL = args.starteval
        config.TRAIN.LR_SCHEDULER.STEPSIZE = [40, 60]
    # if args.pair_loss_weight:
    config.LOSS.PAIR_LOSS_WEIGHT = args.pairlossweight
        
    # output folder
    config.OUTPUT = os.path.join(config.OUTPUT, config.DATA.DATASET, config.TAG)

    config.freeze()


def get_img_config(args):
    """Get a yacs CfgNode object with default values."""
    config = _C.clone()
    update_config(config, args)

    return config
