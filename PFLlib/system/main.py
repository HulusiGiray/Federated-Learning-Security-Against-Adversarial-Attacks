import copy
import torch
import argparse
import os
import time
import warnings
import numpy as np
import torchvision
import logging

from flcore.servers.serveravg import FedAvg

from flcore.trainmodel.models import *

from utils.result_utils import average_data
try:
    from utils.mem_utils import MemReporter
except ModuleNotFoundError:
    MemReporter = None

logger = logging.getLogger()
logger.setLevel(logging.ERROR)

warnings.simplefilter("ignore")
torch.manual_seed(0)

def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")

def normalize_attack_type(value):
    value = value.lower()
    if value in {"none", "label_flipping", "gradient_scaling"}:
        return value
    raise argparse.ArgumentTypeError("Attack type must be one of: none, label_flipping, gradient_scaling.")

def infer_tabular_input_dim(dataset):
    dataset_dir = os.path.join(os.path.dirname(__file__), "..", "dataset", dataset, "train", "0.npz")
    if not os.path.exists(dataset_dir):
        return 115

    with open(dataset_dir, "rb") as handle:
        data = np.load(handle, allow_pickle=True)["data"].tolist()

    features = np.asarray(data["x"])
    if features.ndim == 1:
        return int(features.shape[0])
    return int(features.shape[1])

def run(args):

    time_list = []
    reporter = MemReporter() if MemReporter is not None else None
    model_str = args.model
    input_dim = infer_tabular_input_dim(args.dataset) if "NBaIoT" in args.dataset else None

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        if model_str == "MLR":
            if "MNIST" in args.dataset:
                args.model = Mclr_Logistic(1*28*28, num_classes=args.num_classes).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = Mclr_Logistic(3*32*32, num_classes=args.num_classes).to(args.device)
            elif "NBaIoT" in args.dataset:
                args.model = Mclr_Logistic(input_dim, num_classes=args.num_classes).to(args.device)
            else:
                args.model = Mclr_Logistic(60, num_classes=args.num_classes).to(args.device)

        elif model_str == "CNN":
            if "MNIST" in args.dataset:
                args.model = FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=1024).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
            elif "Omniglot" in args.dataset:
                args.model = FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=33856).to(args.device)

            elif "Digit5" in args.dataset:
                args.model = Digit5CNN().to(args.device)
            else:
                args.model = FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816).to(args.device)

        elif model_str == "DNN":
            if "MNIST" in args.dataset:
                args.model = DNN(1*28*28, 100, num_classes=args.num_classes).to(args.device)
            elif "Cifar10" in args.dataset:
                args.model = DNN(3*32*32, 100, num_classes=args.num_classes).to(args.device)
            elif "NBaIoT" in args.dataset:
                args.model = DNN(input_dim, 128, num_classes=args.num_classes).to(args.device)
            else:
                args.model = DNN(60, 20, num_classes=args.num_classes).to(args.device)

        elif model_str == "NBaIoTDNN_3Layer":
            args.model = NBaIoTDNN_3Layer(input_dim=input_dim, hidden_dims=(128, 64, 32), num_classes=args.num_classes).to(args.device)

        elif model_str == "NBaIoTDNN":
            args.model = NBaIoTDNN(input_dim=input_dim, hidden_dims=(64, 32), num_classes=args.num_classes).to(args.device)

        elif model_str == "NBaIoT1DCNN":
            args.model = NBaIoT1DCNN(input_dim=input_dim, num_classes=args.num_classes).to(args.device)

        elif model_str == "NBaIoTDNN_4Layer":
            args.model = NBaIoTDNN_4Layer(input_dim=input_dim, hidden_dims=(256, 128, 64, 32), num_classes=args.num_classes).to(args.device)

        elif model_str == "ResNet18":
            args.model = torchvision.models.resnet18(pretrained=False, num_classes=args.num_classes).to(args.device)

        elif model_str == "ResNet10":
            args.model = resnet10(num_classes=args.num_classes).to(args.device)

        elif model_str == "ResNet34":
            args.model = torchvision.models.resnet34(pretrained=False, num_classes=args.num_classes).to(args.device)

        elif model_str == "AlexNet":
            args.model = alexnet(pretrained=False, num_classes=args.num_classes).to(args.device)

        elif model_str == "GoogleNet":
            args.model = torchvision.models.googlenet(pretrained=False, aux_logits=False,
                                                      num_classes=args.num_classes).to(args.device)

        elif model_str == "MobileNet":
            args.model = mobilenet_v2(pretrained=False, num_classes=args.num_classes).to(args.device)

        elif model_str == "LSTM":
            args.model = LSTMNet(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes).to(args.device)

        elif model_str == "BiLSTM":
            args.model = BiLSTM_TextClassification(input_size=args.vocab_size, hidden_size=args.feature_dim,
                                                   output_size=args.num_classes, num_layers=1,
                                                   embedding_dropout=0, lstm_dropout=0, attention_dropout=0,
                                                   embedding_length=args.feature_dim).to(args.device)

        elif model_str == "fastText":
            args.model = fastText(hidden_dim=args.feature_dim, vocab_size=args.vocab_size, num_classes=args.num_classes).to(args.device)

        elif model_str == "TextCNN":
            args.model = TextCNN(hidden_dim=args.feature_dim, max_len=args.max_len, vocab_size=args.vocab_size,
                                 num_classes=args.num_classes).to(args.device)

        elif model_str == "Transformer":
            args.model = TransformerModel(ntoken=args.vocab_size, d_model=args.feature_dim, nhead=8, nlayers=2,
                                          num_classes=args.num_classes, max_len=args.max_len).to(args.device)

        elif model_str == "NBaIoTDNN_3Layer":
            args.model = NBaIoTDNN_3Layer(num_classes=args.num_classes).to(args.device)

        elif model_str == "NBaIoTDNN":
            args.model = NBaIoTDNN(num_classes=args.num_classes).to(args.device)

        elif model_str == "NBaIoTDNN_4Layer":
            args.model = NBaIoTDNN_4Layer(num_classes=args.num_classes).to(args.device)

        elif model_str == "AmazonMLP":
            args.model = AmazonMLP().to(args.device)

        elif model_str == "HARCNN":
            if args.dataset == 'HAR':
                args.model = HARCNN(9, dim_hidden=1664, num_classes=args.num_classes, conv_kernel_size=(1, 9),
                                    pool_kernel_size=(1, 2)).to(args.device)
            elif args.dataset == 'PAMAP2':
                args.model = HARCNN(9, dim_hidden=3712, num_classes=args.num_classes, conv_kernel_size=(1, 9),
                                    pool_kernel_size=(1, 2)).to(args.device)

        else:
            raise NotImplementedError

        print(args.model)

        if args.algorithm == "FedAvg":
            args.head = copy.deepcopy(args.model.fc)
            args.model.fc = nn.Identity()
            args.model = BaseHeadSplit(args.model, args.head)
            server = FedAvg(args, i)

        elif args.algorithm == "FedAvg":
            server = FedAvg(args, i)
        else:
            raise NotImplementedError(f"Algorithm {args.algorithm} is not supported. Only FedAvg is available.")

        server.train()

        time_list.append(time.time()-start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")

    average_data(dataset=args.dataset, algorithm=args.algorithm, goal=args.goal, times=args.times)

    print("All done!")

    if reporter is not None:
        reporter.report()

if __name__ == "__main__":
    total_start = time.time()

    parser = argparse.ArgumentParser()

    parser.add_argument('-go', "--goal", type=str, default="test",
                        help="The goal for this experiment")
    parser.add_argument('-dev', "--device", type=str, default="cuda",
                        choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="MNIST")
    parser.add_argument('-ncl', "--num_classes", type=int, default=10)
    parser.add_argument('-m', "--model", type=str, default="CNN",
                        help="Neural network used in training (e.g., NBaIoTDNN, NBaIoTDNN_Small, NBaIoTDNN_Large)")
    parser.add_argument('-lbs', "--batch_size", type=int, default=10)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.005,
                        help="Local learning rate")
    parser.add_argument('-ld', "--learning_rate_decay", type=bool, default=False)
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument('-gr', "--global_rounds", type=int, default=2000)
    parser.add_argument('-tc', "--top_cnt", type=int, default=100,
                        help="For auto_break")
    parser.add_argument('-ls', "--local_epochs", type=int, default=1,
                        help="Multiple update steps in one local epoch.")
    parser.add_argument(
        '--local_early_stop',
        type=str2bool,
        default=False,
        help="FedAvg istemcisinde yerel kayip iyilemesi duden kucukse epoch erken kes.",
    )
    parser.add_argument(
        '--local_early_stop_delta',
        type=float,
        default=1e-4,
        help="Erken durdurma icin bir epoch ortalamasindaki minimum iyilesme (kesirli loss).",
    )
    parser.add_argument(
        '--local_early_stop_patience',
        type=int,
        default=1,
        help="Delta altinda ust uste kaç yerel epoch tolerans.",
    )
    parser.add_argument(
        '--local_early_stop_min_epochs',
        type=int,
        default=1,
        help="Erken durdurmann uygulanabilmesi icin minimum tamamlanan yerel epoch.",
    )
    parser.add_argument('-algo', "--algorithm", type=str, default="FedAvg")
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0,
                        help="Ratio of clients per round")
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False,
                        help="Random ratio of clients per round")
    parser.add_argument('-nc', "--num_clients", type=int, default=20,
                        help="Total number of clients")
    parser.add_argument('-pv', "--prev", type=int, default=0,
                        help="Previous Running times")
    parser.add_argument('-t', "--times", type=int, default=1,
                        help="Running times")
    parser.add_argument('-eg', "--eval_gap", type=int, default=1,
                        help="Rounds gap for evaluation")
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='items')
    parser.add_argument('-ab', "--auto_break", type=bool, default=False)
    parser.add_argument('-dlg', "--dlg_eval", type=bool, default=False)
    parser.add_argument('-dlgg', "--dlg_gap", type=int, default=100)
    parser.add_argument('-bnpc', "--batch_num_per_client", type=int, default=2)
    parser.add_argument('-nnc', "--num_new_clients", type=int, default=0)
    parser.add_argument('-ften', "--fine_tuning_epoch_new", type=int, default=0)
    parser.add_argument('-fd', "--feature_dim", type=int, default=512)
    parser.add_argument('-vs', "--vocab_size", type=int, default=80,
                        help="Set this for text tasks. 80 for Shakespeare. 32000 for AG_News and SogouNews.")
    parser.add_argument('-ml', "--max_len", type=int, default=200)
    parser.add_argument('-fs', "--few_shot", type=int, default=0)
    parser.add_argument('-mr', "--malicious_ratio", type=float, default=0.0,
                        help="Oran kadar client'i malicious secip binary label flipping uygular")
    parser.add_argument('--malicious_count', type=int, default=0,
                        help="Dogrudan malicious client sayisini belirler; 0 ise malicious_ratio kullanilir")
    parser.add_argument('--attack_type', type=normalize_attack_type, default="label_flipping",
                        help="Malicious client saldiri tipi: none, label_flipping, gradient_scaling")
    parser.add_argument('--label_flipping_count', type=int, default=0,
                        help="Karisik saldiri senaryosunda label flipping yapan malicious client sayisi")
    parser.add_argument('--gradient_scaling_count', type=int, default=0,
                        help="Karisik saldiri senaryosunda gradient scaling yapan malicious client sayisi")
    parser.add_argument('--gradient_scale', type=float, default=5.0,
                        help="Gradient scaling benzeri saldirida model update carpani")
    parser.add_argument('--label_flip_rate', type=float, default=1.0,
                        help="Label flipping saldirisinda cevrilecek etiket orani; stealth senaryosu icin 0-1 arasi")
    parser.add_argument('--defense', type=str2bool, default=False,
                        help="Kosinüs benzerliği tabanlı aykırı client savunmasını acar/kapatir")
    parser.add_argument('--learning_based_defense', type=str2bool, default=False,
                        help="Autoencoder tabanli ogrenebilen sunucu savunmasini acar/kapatir")
    parser.add_argument('--neighbor_check', type=str2bool, default=False,
                        help="Server oncesi basit komsu denetimini acar/kapatir")
    parser.add_argument('--neighbor_count', type=int, default=2,
                        help="Her client icin rastgele denetlenecek komsu sayisi")
    parser.add_argument('--unknown_anomaly_detection', type=str2bool, default=True,
                        help="Norm tabanli bilinmeyen anomali uyarilarini acar/kapatir")
    parser.add_argument('--trust_score_threshold', type=float, default=0.45,
                        help="Komsu degerlendirmesinden gelen ortalama guven skoru alt siniri")
    parser.add_argument('--trust_eval_batches', type=int, default=1,
                        help="Her komsu icin trust score hesaplarken kullanilacak batch sayisi")
    parser.add_argument('--ae_hidden_dim', type=int, default=128,
                        help="Update autoencoder hidden boyutu")
    parser.add_argument('--ae_latent_dim', type=int, default=32,
                        help="Update autoencoder latent boyutu")
    parser.add_argument('--ae_epochs', type=int, default=15,
                        help="Her round autoencoder egitim epoch sayisi")
    parser.add_argument('--ae_lr', type=float, default=0.001,
                        help="Autoencoder ogrenme hizi")
    parser.add_argument('--ae_threshold_std', type=float, default=2.0,
                        help="Dinamik AE threshold icin std carpani")
    parser.add_argument('--log_detection_details', type=str2bool, default=True,
                        help="Her round client bazli anomaly reason loglarini yazdirir")

    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0,
                        help="Rate for clients that train but drop out")
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when training locally")
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0,
                        help="The rate for slow clients when sending global model")
    parser.add_argument('-ts', "--time_select", type=bool, default=False,
                        help="Whether to group and select clients at each round according to time cost")
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000,
                        help="The threthold for droping slow clients")

    parser.add_argument('-bt', "--beta", type=float, default=0.0)
    parser.add_argument('-lam', "--lamda", type=float, default=1.0,
                        help="Regularization weight")
    parser.add_argument('-mu', "--mu", type=float, default=0.0)
    parser.add_argument('-K', "--K", type=int, default=5,
                        help="Number of personalized training steps for pFedMe")
    parser.add_argument('-lrp', "--p_learning_rate", type=float, default=0.01,
                        help="personalized learning rate to caculate theta aproximately using K steps")

    parser.add_argument('-M', "--M", type=int, default=5,
                        help="Server only sends M client models to one client at each round")

    parser.add_argument('-itk', "--itk", type=int, default=4000,
                        help="The iterations for solving quadratic subproblems")

    parser.add_argument('-alk', "--alphaK", type=float, default=1.0,
                        help="lambda/sqrt(GLOABL-ITRATION) according to the paper")
    parser.add_argument('-sg', "--sigma", type=float, default=1.0)

    parser.add_argument('-al', "--alpha", type=float, default=1.0)

    parser.add_argument('-pls', "--plocal_epochs", type=int, default=1)

    parser.add_argument('-tau', "--tau", type=float, default=1.0)

    parser.add_argument('-fte', "--fine_tuning_epochs", type=int, default=10)

    parser.add_argument('-dlr', "--dr_learning_rate", type=float, default=0.0)
    parser.add_argument('-L', "--L", type=float, default=1.0)

    parser.add_argument('-nd', "--noise_dim", type=int, default=512)
    parser.add_argument('-glr', "--generator_learning_rate", type=float, default=0.005)
    parser.add_argument('-hd', "--hidden_dim", type=int, default=512)
    parser.add_argument('-se', "--server_epochs", type=int, default=1000)
    parser.add_argument('-lf', "--localize_feature_extractor", type=bool, default=False)

    parser.add_argument('-slr', "--server_learning_rate", type=float, default=1.0)

    parser.add_argument('-et', "--eta", type=float, default=1.0)
    parser.add_argument('-s', "--rand_percent", type=int, default=80)
    parser.add_argument('-p', "--layer_idx", type=int, default=2,
                        help="More fine-graind than its original paper.")

    parser.add_argument('-mlr', "--mentee_learning_rate", type=float, default=0.005)
    parser.add_argument('-Ts', "--T_start", type=float, default=0.95)
    parser.add_argument('-Te', "--T_end", type=float, default=0.98)

    parser.add_argument('-mo', "--momentum", type=float, default=0.1)
    parser.add_argument('-klw', "--kl_weight", type=float, default=0.0)

    parser.add_argument('-fsb', "--first_stage_bound", type=int, default=0)
    parser.add_argument('-ca', "--fedcross_alpha", type=float, default=0.99)
    parser.add_argument('-cmss', "--collaberative_model_select_strategy", type=int, default=1)

    args = parser.parse_args()

    if "NBaIoT" in args.dataset:
        args.num_classes = 2

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"

    print("=" * 50)
    for arg in vars(args):
        print(arg, '=',getattr(args, arg))
    print("=" * 50)

    run(args)
