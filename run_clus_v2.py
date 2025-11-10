#%%
import os, re
import numpy as np
from configs import ConfigSelector
from collections import defaultdict

class CreateSettingsSSL(ConfigSelector):
    def __init__(self,   arffs_path,
                         data_path,
                         dataset, 
                         model_name, 
                         fraction_labeled, 
                         method, 
                         learning_setting,
                         learning_task,
                         seed = 42,
                         ):
        
        super(CreateSettingsSSL, self).__init__()
        
        self.arffs_path = arffs_path
        self.data_path = data_path
        
        self.dataset = dataset
        self.model_name = model_name
        self.fraction_labeled = fraction_labeled
        self.method = method
        self.learning_setting = learning_setting
        self.learning_task = learning_task
        self.seed = seed
        
        self.out_features = {"deit-base": 768, "vit-base": 768}

        self.data_path = os.path.join(
            self.data_path, 
            f'{self.dataset}',
            f'{self.model_name}',
            )
        
        self.out_dim = self.out_features[self.model_name]        
        settings_dict = self.create_general_settings()
        settings_dict = self.learning_task_setting(settings_dict)
        self.settings_dict = self.create_settings(settings_dict)
        
    def sort_alphanumeric(self, data):  
       """https://stackoverflow.com/questions/4813061/non-alphanumeric-list-order-from-os-listdir"""
        
       convert = lambda text: int(text) if text.isdigit() else text.lower()
       alphanum_key = lambda key: [ convert(c) for c in re.split('([0-9]+)', key) ] 
       return sorted(data, key=alphanum_key)
    
    def create_general_settings(self):
    
        settings_dict = {"[General]": [f"RandomSeed = {self.seed}",
                                        "Verbose = 1"],
                                
                            "[Data]":[f"File = ../../../labeled_features.arff", 
                                        "TestSet = ../../../test_features.arff"],
                                    
                            "[Tree]": ["Heuristic = VarianceReduction"],
                            
                            "[Output]": ["TrainErrors = Yes",
                                            "TestErrors = Yes",
                                            "WritePredictions = Test"],
                            
                            "[Attributes]": [f"Descriptive = 1-{self.out_dim}"],     

                            "[SemiSupervised]": ["SemiSupervisedMethod = PCT",
                                                "InternalFolds = 4",
                                                ],               
                            }
        return settings_dict
    
    def learning_task_setting(self, settings_dict):

        if self.learning_task == "mlc":
            settings_dict["[Attributes]"].insert(0, f"Target = {self.out_dim + 1}-{self.out_dim + 1 + self.n_classes - 1}")
 
        elif self.learning_task == "mcc":
            settings_dict["[Attributes]"].insert(0, f"Target = {self.out_dim + 1}")
            
        return settings_dict
    
    def create_settings_ssl_pct(self, settings_dict):
        ''' 
        PCT + SSL
        '''
        settings_dict['[Data]'].insert(1, f"PruneSet = ../../../labeled_features.arff")
        settings_dict["[SemiSupervised]"].insert(1, "PruningWhenTuning = Yes")
        settings_dict["[UnlabeledData]"] = [f"File = '../../../unlabeled_features.arff"]
        return settings_dict
    
    def create_settings_ssl_rf(self, settings_dict):
        ''' 
        RF + SSL
        '''
        settings_dict["[Ensemble]"] = ["Iterations = 100",
                                        f"EnsembleMethod = RForest",
                                        "SelectRandomSubspaces = SQRT",
                                        "NumberOfThreads = 8"]         
        settings_dict["[SemiSupervised]"].insert(1, "PruningWhenTuning = No")
        settings_dict["[UnlabeledData]"] = [f"File = '../../../unlabeled_features.arff"]
        return settings_dict

    def create_settings_sl_pct(self, settings_dict):
        ''' 
        PCT + SL
        '''
        settings_dict['[Data]'].insert(1, f"PruneSet = ../../../labeled_features.arff")
        settings_dict["[SemiSupervised]"].insert(1, "PruningWhenTuning = Yes")
        settings_dict["[SemiSupervised]"].insert(2, "PossibleWeights = 1")
        
        return settings_dict
    
    def create_settings_sl_rf(self, settings_dict):
        ''' 
        RF + SL
        '''
        settings_dict["[Ensemble]"] = ["Iterations = 100",
                                        f"EnsembleMethod = RForest",
                                        "SelectRandomSubspaces = SQRT",
                                        "NumberOfThreads = 8"]
        settings_dict["[SemiSupervised]"].insert(1, "PruningWhenTuning = No")
        settings_dict["[SemiSupervised]"].insert(2, "PossibleWeights = 1")
        return settings_dict

    def create_settings(self, settings_dict):
        
        if self.method == "PCT" and self.learning_setting == "ssl": 
            self.create_settings_ssl_pct(settings_dict)
        elif self.method == "RForest" and self.learning_setting == "ssl": 
            self.create_settings_ssl_rf(settings_dict)
        elif self.method == "PCT" and self.learning_setting == "sl":  
            self.create_settings_sl_pct(settings_dict)
        elif self.method == "RForest" and self.learning_setting == "sl":  
            self.create_settings_sl_rf(settings_dict)
        return settings_dict

    @staticmethod
    def _create_arff_dense(xs, ys, learning_task, file_handle):
        if len(xs) != len(ys):
            raise ValueError(f"len(features) = {len(xs)} != {len(ys)} = len(targets)")
        for x, y in zip(xs, ys):
            if learning_task == "mlc":
                line = ",".join(str(c) for space in [x, y] for c in space)
            elif learning_task == "mcc":
                line = ",".join(str(c) for c in x)
                line = ",".join([line, y])
            print(line, file=file_handle)
            
    @staticmethod
    def _arff_header_row(i, is_feature, values):
        column_name = f"feature{i + 1}" if is_feature else f"target{i + 1}"
        return f"@attribute {column_name} {values}"

    def read_data(self, f_path, t_path):
        features = np.load(f_path)
        targets = np.load(t_path).astype(int).astype(str)
        return features, targets
            
    def create(self):                
        splits = ['labeled', 'unlabeled', 'test']
        df = defaultdict(dict)
        
        print(f'Fraction: {self.fraction_labeled}%')
        for i, split in enumerate(splits):

            features, targets = self.read_data(
                os.path.join(
                    self.data_path, 
                    split,
                    f'fraction_{self.fraction_labeled}',
                    f'seed_{self.seed}',
                    'features.npy'
                    ), 
                os.path.join(
                    self.data_path, 
                    split, 
                    f'fraction_{self.fraction_labeled}',
                    f'seed_{self.seed}',
                    'labels.npy'
                    ), 
                )   
            
            print(f"Features ({split}) shape: {features.shape}")
            print(f"Targets ({split}) shape: {targets.shape}")
            print()
            
            df['features'][split] = features
            df['targets'][split] = targets
            
        store_path_data =    [f"{self.arffs_path}", 
                                f"{self.method}",
                                f"{self.dataset}", 
                                f"{self.model_name}",
                                f"fraction_{self.fraction_labeled}",
                                f"seed_{self.seed}",
                                ]
            
        store_path_settings = [f"{self.arffs_path}", 
                              f"{self.method}",
                              f"{self.dataset}", 
                              f"{self.model_name}", 
                              f"fraction_{self.fraction_labeled}",
                              f"seed_{self.seed}",
                              f"{self.learning_setting}"]
        
        store_path_data = "/".join(store_path_data) 
        store_path_settings = "/".join(store_path_settings) 
        
        if not os.path.exists(store_path_data):
            os.makedirs(store_path_data)
 
        if not os.path.exists(store_path_settings):
            os.makedirs(store_path_settings)
        
        with open(store_path_settings + "/features.s", 'w') as f: 
            for key, value in self.settings_dict.items(): 
                print('\n%s' % key, file=f)
                for v in value:
                    print('%s' % v, file=f)
        
        for split in splits:
            file_name = "/".join([store_path_data, f"{split}_features.arff"])     
            if os.path.exists(file_name):
                info_message("The path: {} exists...skipping. Creating only settings file.", file_name)
                continue
            
            else:
                with open(file_name, "w", newline='') as f:
                    print(f"@relation {self.dataset}", file=f)
                    for i in range(df['features'][split].shape[1]):        
                        print(self._arff_header_row(i, True, "numeric"), file=f)
                    
                    if self.learning_task == "mlc":
                        for j in range(df['targets'][split].shape[1]):
                            print(self._arff_header_row(i+1+j, False, "{0, 1}"), file=f)

                    elif self.learning_task == "mcc":
                        targ_string = set(np.array((self.sort_alphanumeric(np.unique(df['targets'][split])))).astype(int))
                        print(self._arff_header_row(i+1, False, f"{targ_string}"), file=f)

                    print("@data", file=f)
                    self._create_arff_dense(df['features'][split], df['targets'][split], self.learning_task, f)


config = {
    "arffs_path": 'arffs',
    'data_path': 'features',
    'dataset': 'UCM_mcc',
    'model_name': 'deit-base',
    'fraction_labeled': 5,
    'method': 'PCT',
    'learning_setting': 'sl',
    'learning_task': 'mcc',
    'seed': 42
    }

cs = CreateSettingsSSL(**config)
    
cs.create()