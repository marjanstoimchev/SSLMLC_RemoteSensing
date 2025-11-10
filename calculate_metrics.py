import numpy as np
from configs import ConfigSelector
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score
from sklearn.metrics import hamming_loss
from sklearn.metrics import coverage_error
from sklearn.metrics import label_ranking_loss
from sklearn.metrics import zero_one_loss
from sklearn.metrics import roc_auc_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import label_ranking_average_precision_score

def info_message(message, *args, end="\n"):
    print(message.format(*args), end=end) 

def create_path(path):
    if not os.path.exists(path):
        os.makedirs(path) 
    return path

def findmax(outputs):
    Max = -float("inf")
    index = 0
    for i in range(outputs.shape[0]):
        if outputs[i] > Max:
            Max = outputs[i]
            index = i
    return Max, index

def OneError(outputs, test_target):
    test_data_num = outputs.shape[0]
    class_num = outputs.shape[1]
    num = 0
    one_error = 0
    for i in range(test_data_num):
        if sum(test_target[i]) != class_num and sum(test_target[i]) != 0:
            Max, index = findmax(outputs[i])
            num = num + 1
            if test_target[i][index] != 1:
                one_error = one_error + 1
    return one_error / num

def calculate_scores(y_scores, n_classes):
    scores = []
    for chunk in np.array_split(y_scores, n_classes, axis = 1):
        norm_chunk = chunk / np.sum(chunk, axis = 1)[:, None]
        y_pos = norm_chunk[:, 0]
        scores += [y_pos]
    return np.array(scores).T

def read_arff(path):
    values = []
    with open(path,'r') as f:
        lines = f.readlines()
        for i, line in enumerate(lines):
            if not line.startswith(('@DATA', '@RELATION', '@ATTRIBUTE')) and not line.isspace():
                line = line.strip()
                values.append(np.array(line.split(',')))
    return np.array(values)

def flatten(l):
    return [item for sublist in l for item in sublist]

def sort(class_indices, lst):
    return np.array([x for _,x in sorted(zip(class_indices, lst))])
    
def get_mcc_metrics(Y):
    
    y_true, y_targs_hot, y_pred, y_scores = Y['y_true'], Y['y_true_hot'], Y['y_pred'], Y['y_scores']
    metric_names = ["micro f1", "micro recall", "micro precision",
                    "macro f1", "macro recall", "macro precision",
                    "accuracy", "hamming loss", "auprc"]

    micro_f1 = f1_score(y_true, y_pred, average='micro')
    micro_recall = recall_score(y_true, y_pred, average='micro')
    micro_precision = precision_score(y_true, y_pred, average='micro')
    
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    macro_recall = recall_score(y_true, y_pred, average = "macro")
    macro_precision = precision_score(y_true, y_pred, average = "macro", zero_division=0)
    
    hl = hamming_loss(y_true, y_pred) 
    accuracy = accuracy_score(y_true, y_pred)
    auprc = average_precision_score(y_targs_hot, y_scores, average="macro")
    
    metrics = [micro_f1, micro_recall, micro_precision,
               macro_f1, macro_recall, macro_precision,
               accuracy, hl, auprc]

    
    dict_metrics = {name: [metric] for name, metric in zip(metric_names, metrics)}
    df = pd.DataFrame(dict_metrics).T     
    return df


def get_mlc_metrics(Y):
    y_true, y_pred, y_scores = Y['y_true'], Y['y_pred'], Y['y_scores']
                
    metric_names = ["ranking loss", "one error", "coverage",
                    "average auprc", "weighted auprc", #"average auroc",
                    "micro f1", "micro recall", "micro precision",
                    "macro f1", "macro recall", "macro precision",
                    "subset accuracy", "hamming loss",
                    "ml_f_one", "ml_recall", "ml_precision"
                    ]
        
    r_loss = label_ranking_loss(y_true, y_scores)
    oe = OneError(y_scores, y_true)
    coverage = coverage_error(y_true, y_scores)
    
    average_auprc = average_precision_score(y_true, y_scores, average="macro")
    weighted_auprc = average_precision_score(y_true, y_scores, average="weighted")
    
    micro_f1 = f1_score(y_true, y_pred, average='micro')
    micro_recall = recall_score(y_true, y_pred, average = "micro")
    micro_precision = precision_score(y_true, y_pred, average = "micro")
    
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    macro_recall = recall_score(y_true, y_pred, average = "macro")
    macro_precision = precision_score(y_true, y_pred, average = "macro", zero_division=0)
    
    subset_accuracy = accuracy_score(y_true, y_pred)
    hl = hamming_loss(y_true, y_pred)
    
    ml_f_one     = f1_score(y_true, y_pred, average='samples')
    ml_recall    = recall_score(y_true, y_pred, average = "samples")
    ml_precision = precision_score(y_true, y_pred, average = "samples", zero_division=0)

    metrics = [r_loss, oe, coverage,
               average_auprc, weighted_auprc, #average_auroc,
               micro_f1, micro_recall, micro_precision,
               macro_f1, macro_recall, macro_precision,
               subset_accuracy, hl,
               ml_f_one, ml_recall, ml_precision]
    
    dict_metrics = {name: [metric] for name, metric in zip(metric_names, metrics)}
    df = pd.DataFrame(dict_metrics).T        
    return df

class ReadCLUSPredictions(ConfigSelector):
    def __init__(self, root_dir, dataset, model_name, learning_task, learning, learning_approach):
        super(ReadCLUSPredictions,self).__init__()
        self.root_dir = root_dir
        self.dataset = dataset
        self.model_name = model_name
        self.learning_task = learning_task 
        self.learning = learning
        self.learning_approach = learning_approach
        self.read_path = [self.root_dir, 
                          f"arffs", 
                          self.learning_approach, 
                          self.dataset, 
                          self.model_name]

        if self.learning_task == "mlc":
            self.get_metrics = get_mlc_metrics
            
        elif self.learning_task == "mcc":
            self.get_metrics = get_mcc_metrics

        info_message("Dataset: {}, number of classes: {}", self.dataset, self.n_classes)
        
    def get_predictions_mlc(self, X, threshold = 0.5):
        y_true = X[:, :self.n_classes].astype(float)
        y_scores_not_processed = X[:, -self.n_classes * 2 - 1:-1].astype(float)
        
        scores = []
        for chunk in np.array_split(y_scores_not_processed, self.n_classes, axis = 1):
            norm_chunk = chunk / np.sum(chunk, axis = 1)[:, None]
            y_pos = norm_chunk[:, 0]
            scores += [y_pos]
            
        y_scores = np.array(scores)
        y_scores =  np.array(scores).T
        y_pred = (y_scores > threshold).astype(float)

        Y = dict()
        Y['y_scores'] = y_scores
        Y['y_pred']   = y_pred
        Y['y_true']   = y_true
        return Y
        
    def get_predictions_mcc(self, X):
        
        if self.learning_approach == "PCT":
            y_scores  = X[:, 2 + self.n_classes + 2:-1].astype('float')
            y_pred    = X[:, 2 + self.n_classes + 1].astype('float')
            
        elif self.learning_approach == "RForest":
            y_scores  = X[:, 2:-1].astype('float')
            y_pred    = X[:, 1].astype('float')
             
        class_indices = sorted(list(range(self.n_classes)), key=str)
        scores = []
        for score in y_scores:
            scores  += [sort(class_indices, score) / sum(score)]
             
        y_true     = X[:, 0].astype('int')
        y_true = np.array(y_true).reshape(-1, 1)
        y_pred = np.array(y_pred).reshape(-1, 1)    
        y_scores = np.array(scores)
        encoder    = OneHotEncoder(handle_unknown='ignore')
        y_true_hot = encoder.fit_transform(y_true).toarray()
        
        Y = dict()
        Y['y_scores']   = y_scores
        Y['y_pred']     = y_pred
        Y['y_true']     = y_true
        Y['y_true_hot'] = y_true_hot        
        return Y
    
    def get_predictions(self, X):
        if self.learning_task == "MLC": 
            return self.get_predictions_mlc(X)
        elif self.learning_task == "MCC":
            return self.get_predictions_mcc(X)

    def run_per_seed(self, fraction_labeled, seeds):
        Df = []
        for seed in seeds:    
            sub_path = [
                f"fraction_{int(100 * fraction_labeled)}",
                f"seed_{seed}",  
                learning, 
                "features.test.pred.arff"
                ]
            
            full_path = flatten([self.read_path, sub_path])    
            full_path = "/".join(full_path)
            X  = read_arff(full_path)
            Y  =  self.get_predictions(X)   
            df = self.get_metrics(Y)
            df = df.rename(columns = {0: f"seed_{seed}"})
            df.index.name = "metrics"
            Df += [df]          
        Df  = pd.concat(Df, axis = 1)
        return Df
    
    def run_per_fraction_labeled(self, **kwargs):
        
        new_model_name = kwargs['new_model_name']
        fractions_labeled = kwargs['fractions_labeled']
        seeds = kwargs['seeds']
        save = kwargs['save']
        base_save_path = kwargs['base_save_path']
        
        for fraction_labeled in tqdm(fractions_labeled):
            Df = self.run_per_seed(fraction_labeled, seeds) 
            
            save_path = "/".join([f"{base_save_path}",
                                  f"{self.learning_task}",
                                  f"{self.learning_approach}",
                                  f"{self.dataset}",
                                  f"{new_model_name}",
                                  f"{self.learning}",
                                  f"labeled_{int(100 * fraction_labeled)}"])  
        
            if save:
                create_path(save_path)
                Df.to_csv(f"{save_path}/metrics.txt", sep = "\t") 
            else:
                Df = pd.read_csv(f"{save_path}/metrics.txt", sep = "\t")       
        return Df

learning_task = "mcc"
dataset = "UCM_mcc"

learnings = [
    "sl", 
    "ssl"
    ]

learnning_approaches = [
    #"RForest", 
    "PCT"
    ]

model_names = {
    "deit-base": "deit-base",
    }
               
fractions_labeled = [0.01, 0.05]
seeds = [42]

for learning in learnings:
    for learning_approach in learnning_approaches:
        base_save_path = f"{root_dir}/RESULTS/METRICS/"
        for model_name, new_model_name in model_names.items():
            
            reader = ReadCLUSPredictions(
                root_dir, 
                dataset,
                model_name,
                learning_task,
                learning, 
                learning_approach,
                )
        
            Df = reader.run_per_fraction_labeled(
                new_model_name = new_model_name,
                fractions_labeled = fractions_labeled, 
                seeds = seeds, 
                save = True,
                base_save_path = base_save_path)


