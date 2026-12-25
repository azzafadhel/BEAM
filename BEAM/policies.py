"""Policies for BEAM"""
import numpy as np
import copy
from BEAM.models import UnlabelSelector,KnnModel
import sys
from scipy.sparse import find
import ctypes
import os
from os.path import dirname, join as pjoin
import scipy.io as sio
import time


def merge_sort(p, q, top_ind, budget):
   
    
 
    n = q.size
    sum_to_return = 0
    i = 0
    j = 0
    while j < len(top_ind) and p[top_ind[j]]==0:
        j= j+1
    k = 0

    while i<budget and k<n:
        if j < len(top_ind) and p[top_ind[j]]> q[k]:
            sum_to_return += p[top_ind[j]]
            condition1 = True
            while condition1 and j < len(top_ind)-1:  
                j= j+1
                condition1 = p[top_ind[j]]==0
                    
        else:
            sum_to_return +=  np.take(q,k)
            k=k+1
        i = i+1
    
    while i<budget and j < len(top_ind):  
        sum_to_return += p[top_ind[j]]
        condition2 = True
        while condition2 and j < len(top_ind)-1:  
                j= j+1
                condition2 =  p[top_ind[j]]==0
        i=i+1
    
    return sum_to_return


class Utility(object):
   

    def __init__(self):
        pass

    def get_scores(self, model, data, test_indices,budget,points):
        pass


class OneStep(Utility):
   

    def __init__(self):
        pass

    def get_scores(self, model, data, test_indices,budget,points):
    

        expected_utilities = model.predict(data, test_indices) + \
            sum(data.observed_labels)
        return expected_utilities
        # return probability estimation


class TwoStep(Utility):

    def __init__(self):
        self.selector = UnlabelSelector()

        self.beamUtility = BEAMUt()
        pass

    
    def get_scores(self, model,data,test_indices,budget,points):
    
        num_test = test_indices.size

        expected_utilities = np.zeros((num_test,1))
        
        unlabeled_ind = self.selector.filter(data, points)

        probabilities = model.predict(data,unlabeled_ind)

        testProbs = model.predict(data,test_indices)

        probs = np.zeros((points.size,1))
        
        probs[data.train_indices] = np.array(data.observed_labels, ndmin=2).T
        
        probs[test_indices] = testProbs

        all_probs = np.tile(probs, (16, 1))
        unlabeled_probs = all_probs[unlabeled_ind]

        reverse_ind = np.ones((points.size,1))*-1
        reverse_ind[unlabeled_ind]= \
            np.arange(0,unlabeled_ind.size).reshape((unlabeled_ind.size,1))

        reverse_ind = reverse_ind.astype(int)


        probabilities[::-1].sort()

        p_max = np.amax(probabilities)

        probabilities_including_negative = np.append(probabilities,
            1-probabilities,axis=1)

        unlabeledWeights = model.weight_matrix.tolil(copy=True)

        unlabeledWeights[data.train_indices,:]=0
        
        fake_data = copy.deepcopy(data)
        
        for i in range(num_test):
            this_test_ind = test_indices[i].astype(int)

            fake_train_ind = np.append(data.train_indices,this_test_ind)

            fake_test_ind = find(unlabeledWeights[:,this_test_ind])[0]

            p = probabilities.copy()

            a = np.take(reverse_ind,this_test_ind)
            b = np.take(reverse_ind,fake_test_ind)
            
            a = a[a>=0].astype(int)
            b = b[b>=0].astype(int)
            
            p[a]=0
            p[b]=0

            pstar = np.zeros((2,1))

            for j in range(2):
                
                fake_data.observed_labels = np.append(data.observed_labels,j)
                fake_data.train_indices = fake_train_ind

                fake_predictions = model.predict(fake_data,fake_test_ind)

                p_max = np.amax(p)

                pstar[1-j][0] = max(p_max, np.amax(fake_predictions))+j+ \
                    sum(data.observed_labels)

            expected_utilities[i]= np.matmul(probabilities_including_negative[
                reverse_ind[test_indices[i]]],pstar) 
        
        return expected_utilities
        
class BEAMUt(Utility):

    def __init__(self):
        self.selector = UnlabelSelector()
        pass

    def knnbound(self, model, data, points, test_indices, budget):
      
        observed_labels = np.asarray(data.observed_labels)
        train_indices = np.asarray(data.train_indices)
        mask = observed_labels == 1
        sparseMatrixColumnIndicesPos = train_indices[mask].astype(int)
        sparseMatrixColumnIndicesNeg = train_indices[~mask].astype(int)
        end = model.weight_matrix.shape[0]
        
        
        
        knn_weights = model.similarities
        in_train = np.isin(model.ind, data.train_indices)
        knn_weights[in_train] =  0
        max_weight = np.max(knn_weights[test_indices.astype(int),0:min(end,len(data.train_indices)+1)] ,axis=1)

        successes = model.weight_matrix[test_indices,:][:,
                                        sparseMatrixColumnIndicesPos].toarray().sum(axis=1)
        
        failures = model.weight_matrix[test_indices,:][:,
                                        sparseMatrixColumnIndicesNeg].toarray().sum(axis=1)

        max_alpha = 0.1 + successes + max_weight

        min_beta = .9 + failures

        #begin pasted code

        bound = np.divide(max_alpha,(max_alpha+min_beta))

        if budget<=1:
            bound = np.amax(bound)
        else:
            bound[::-1].sort()
            bound = bound[0:budget]
            
        return bound

    def get_scores(self, model,data,test_indices,budget,points,probabilities,
         do_pruning):
    
        
        print("Starting score function")
 

        num_test = test_indices.size

        expected_utilities = np.zeros((num_test,1))

        unlabeled_ind = self.selector.filter(data, points)

        probs = np.zeros((points.size,1))

        probs[data.train_indices] = np.array(data.observed_labels, ndmin=2).T
        
        probs[test_indices] = probabilities

        all_probs = np.tile(probs, (16, 1))
        unlabeled_probs = all_probs[unlabeled_ind]

     
        reverse_ind = np.ones((points.size,1))*-1
        reverse_ind[unlabeled_ind]= np.arange(0,
            unlabeled_ind.size).reshape((unlabeled_ind.size,1))

        top_ind = np.argsort(-unlabeled_probs,axis = 0,kind = 'stable')

        cur_future_utility = np.sum(probabilities[0:budget,:])

        probabilities_including_negative = np.append(probabilities,
            1-probabilities,axis=1)

        fake_data = copy.deepcopy(data)

        unlabeledWeights = model.weight_matrix.tolil(copy=True)

        unlabeledWeights[data.train_indices,:]=0
        

        if do_pruning:
            prob_upper_bound = self.knnbound(model, data, points,
                test_indices, budget)

            future_utility_if_neg = np.sum(probabilities[0:budget])

            max_num_influence = model.k
            
            print("max_num_influence",max_num_influence)
   

            if max_num_influence>= budget:
                future_utility_if_pos = np.sum(prob_upper_bound[1:budget])

            else:
                tmp_ind = top_ind[0:(budget-max_num_influence)]
                future_utility_if_pos = np.sum(probabilities[tmp_ind]) + \
                    np.sum(prob_upper_bound[0:max_num_influence])

            
            future_utilities= np.zeros((1,2))
            future_utilities[0][0]=future_utility_if_pos
            future_utilities[0][1]=future_utility_if_neg
            
            future_utility = np.matmul(probabilities_including_negative,
                future_utilities.T)


            future_utility_bound=  future_utility - cur_future_utility

            upper_bound_of_score = probabilities + future_utility_bound
            
            pruned = np.zeros((num_test,1))
            current_max =-1
        

        utilities = np.zeros(test_indices.shape)

        for i in range(num_test):

            if do_pruning and pruned[i]:
                continue

            this_test_ind = test_indices[i].astype(int)

            fake_train_ind = np.append(data.train_indices,this_test_ind)

            fake_test_ind = np.nonzero(unlabeledWeights[:,this_test_ind])[0]

            pstar = np.zeros((2,1))

            p = unlabeled_probs.copy()

            a = np.take(reverse_ind,this_test_ind)
            b = np.take(reverse_ind,fake_test_ind)
            c = np.take(reverse_ind,test_indices)
            
            a = a[a>=0].astype(int)
            b = b[b>=0].astype(int)
            c = c.astype(int)
            
            p[a]=0
            p[b]=0

            this_test_probs = unlabeled_probs[c]
            this_test_probs = np.append(this_test_probs,1-this_test_probs,
                axis=1)


            fake_data.observed_labels = np.append(data.observed_labels,0)
                
            fake_data.train_indices = fake_train_ind

            fake_predictions = model.predict(fake_data,fake_test_ind)
            
            q = np.sort(fake_predictions, axis=0)
            q = q[::-1]

            pstar[1][0] = merge_sort(p,q,top_ind,budget)


            fake_data.observed_labels = np.append(data.observed_labels,1)
            fake_data.train_indices = fake_train_ind
            fake_predictions = model.predict(fake_data,fake_test_ind)
            q = np.sort(fake_predictions, axis=0)
            q = q[::-1]

            pstar[0][0] = merge_sort(p,q,top_ind,budget)

            for j in range(2):
                
                fake_data.observed_labels = np.append(data.observed_labels,j)
                
                fake_data.train_indices = fake_train_ind

                fake_predictions = model.predict(fake_data,fake_test_ind)
                
                q = np.sort(fake_predictions, axis=0)
                q = q[::-1]

                pstar[1-j][0] = merge_sort(p,q,top_ind,budget)
            
            
            expected_utilities[i]= np.matmul(this_test_probs[i],pstar)

            utilities[i] = probabilities[i]+expected_utilities[i]- \
                cur_future_utility
            if do_pruning and utilities[i]>current_max:
                current_max = utilities[i]
                pruned[upper_bound_of_score <= current_max] = True


        return utilities
        
        
        
  



class Policy(object):
   

    def __init__(self, utility, model):
        pass

    def choose_next(self):
        pass


class ArgMaxPolicy(Policy):
   

    def __init__(self, problem, model=None, utility=None):
        if not model:
            model = KnnModel(problem)
        if not utility:
            utility = OneStep()
        self.model = model
        self.utility = utility

    def choose_next(self, data, test_indices, budget,points):
    

        if test_indices.size ==1:
            return test_indices[0]
        scores = self.utility.get_scores(self.model,data,test_indices,
            budget,points)
        
        max_index = np.argmax(scores)

        chosen_x_index = test_indices[max_index]
        
        return chosen_x_index


class BEAMPolicy(Policy):
   

    def __init__(self, problem, model=None, utility=None, do_pruning = True):
        if not model:
            model = KnnModel(problem)
        if not utility:
            utility = BEAMUt()
        self.model = model
        self.utility = utility
        self.do_pruning = do_pruning






    def choose_next(self, data, test_indices, budget, points, batch_size):
       
        if budget < batch_size:
            # If budget is less than batch_size, return the top `budget` points
            batch_size = budget

        if test_indices.size <= batch_size:
            return test_indices  # If fewer points are available than batch_size, return all

        # Get probabilities for all test indices
        probabilities = self.model.predict(data, test_indices)
        argsort_ind = (-probabilities).argsort(axis=0)  # Sort probabilities in descending order
        probabilities = probabilities[argsort_ind[:, 0]]
        test_indices = test_indices[argsort_ind[:, 0]]

        # Get BEAM utility scores for all test indices
        scores = self.utility.get_scores(self.model, data, test_indices, budget, points, probabilities, self.do_pruning)

        # Select the top `batch_size` points with the highest scores
        top_indices = np.argsort(scores, axis=0)[-batch_size:].flatten()  # Get indices of top `batch_size` scores
        chosen_x_indices = test_indices[top_indices]  # Map to original indices

        return chosen_x_indices