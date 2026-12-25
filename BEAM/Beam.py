"""BEAM code for various policies"""
import pandas as pd
from .policies import *
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.font_manager import FontProperties
from .models import *
from .createdata import DATA_DIR
from math import ceil
import os
import errno
import time
#import sys

RESULTS_DIR = os.path.join(os.path.dirname(DATA_DIR), "results")
CANDIDATES_FILE = os.path.join(DATA_DIR, "unlabeled_500_laser_power.csv")

class beam(object):

    def __init__(self, random=True, jitter = False, visual=False, problem = ToyProblem,utility = 2, do_pruning = True):
    

        self.visual = visual
        self.random = random
        self.problem = problem(jitter)
        self.utilityvalue = utility

        if random:
            self.model = RandomModel()
        else:
            self.model = KnnModel(self.problem, k = 5)
            print("Knn Model Selected")
        
        self.iteration = 0

        if utility== 1:
            self.utility = OneStep()
            self.selector = UnlabelSelector()
            self.policy = ArgMaxPolicy(self.problem, self.model,  self.utility)
        elif utility == 2:
            self.utility = TwoStep()
            self.random = False
            random = False
            print("two-step utility selected. Overriding random in favor of argmax")
            self.selector = TwoStepPruningSelector()
            self.policy = ArgMaxPolicy(self.problem, self.model,  self.utility)
        elif utility ==3:
            self.utility = BEAMUt()
            self.random = False
            random = False
            print("BEAM utility selected. Overriding random in favor of argmax")
            self.selector = UnlabelSelector()
            self.unlabel_selector = UnlabelSelector()
            self.policy = BEAMPolicy(self.problem, self.model,  self.utility, do_pruning= do_pruning)
        

        
        
    def run(self, budget, batch_size): # saving added
   
        os.makedirs(RESULTS_DIR, exist_ok=True)
        starting_budget = budget
        np.random.seed(8)
        positive_indices = [i for i, x in enumerate(self.problem.labels_deterministic) if x > 0]
        total_positives = len(positive_indices)  # Total number of `1`s in the dataset
        firstObsIndex = 14 
        firstPointValue = self.problem.oracle_function([firstObsIndex])[0]  # Single query
        

        
        
        currentData = Data()
        currentData.new_observation(firstObsIndex, firstPointValue)
        budget -= 1  # Decrement budget by 1 for the initial query
        
        firstObsIndex1 = 22
        firstPointValue1 = self.problem.oracle_function([firstObsIndex1])[0]  # Single query
        currentData.new_observation(firstObsIndex1, firstPointValue1)
        print("Selected point is index:", firstObsIndex1)
        totalrewards = firstPointValue + firstPointValue1
        budget -= 1
        

        
        i = 0

        # Initialize a list to store step-wise data
        step_data = []

        # Add the initial step to the data
        step_data.append({
            "Step": i,
            "Indices": [firstObsIndex],
            "Rewards": [firstPointValue],
            "Total Rewards": totalrewards,
            "Percentage Discovered": (totalrewards / total_positives) * 100
        })
        
   

        while budget > 0:          #totalrewards < total_positives:  # Continue until all `1`s are found
            
            self.iteration += 1
            i += 1
            print("Step ", i)
            print("Budget", budget)

            test_indices = self.selector.filter(currentData, self.problem.points,
                                            self.model, self.policy, self.problem, budget)

            start = time.time()
            x_indices = self.policy.choose_next(currentData, test_indices, budget, self.problem.points, batch_size)  # Get `batch_size` points
            end = time.time()
            print("Time for policy choose next: ", end - start)
            print("Selected indices: ", x_indices)

            y_values = self.problem.oracle_function(x_indices)  # Query `batch_size` points
            for x_index, y in zip(x_indices, y_values):
                currentData.new_observation(x_index, y)
                totalrewards += y

            budget -= batch_size  # Decrement budget by `batch_size`

            print("Budget", budget)
            print("Batch size", batch_size)
            print("Total rewards:", totalrewards)

            if self.visual:
                for x_index, y in zip(x_indices, y_values):
                    self.add_points(x_index, y)

            # Add the current step to the data
            step_data.append({
                "Step": i,
                "Indices": x_indices,
                "Rewards": y_values,
                "Total Rewards": totalrewards,
                "Percentage Discovered": (totalrewards / total_positives) * 100
            })

        # Convert step data to a pandas DataFrame
        df = pd.DataFrame(step_data)

        # Save the DataFrame to a CSV file
        df.to_csv(os.path.join(RESULTS_DIR, f"Beam_results_firstObsIndex_{firstObsIndex}_batch_size_{batch_size}.csv"), index=False)
        print("Step-wise data saved to 'Beam_results.csv'.")

        # Generate the scatter plot
        self.generate_plot(df, total_positives,firstObsIndex,batch_size)
        
        
        
        
        # === Step 1: Load new candidate dataset ===
        if not os.path.exists(CANDIDATES_FILE):
            print(f"No candidate file at {CANDIDATES_FILE}; skipping candidate selection.")
            return totalrewards
        new_data_df = pd.read_csv(CANDIDATES_FILE)  # no label column
        new_points = new_data_df.values 
        # === Step 3: Get offset (current length before adding new data) ===
        offset = self.problem.points.shape[0]

        # === Step 4: Append new data to problem points ===
        self.problem.points = np.vstack([self.problem.points, new_points])

        # === Step 5: Rebuild the KNN model using all data (old + new) ===
        self.model = KnnModel(self.problem)

        # === Step 7: Define test indices for new (unlabeled) data ===
        external_indices = np.arange(offset, offset + len(new_points))


        self.policy = BEAMPolicy(self.problem, self.model,  self.utility, do_pruning= True)
        
        # === Step 8: Use the policy to choose top-k candidates from new data ===
        # === Step 8: Loop over different top-k values and save results ===
        for k in [2, 5, 10, 15, 20, 50]:
            print(f"\nSelecting top-{k} candidates from external data...")

            chosen_k_indices = self.policy.choose_next(
                currentData,
                external_indices,
                budget=k,
                points=self.problem.points,
                batch_size=k
            )

            # Save or display results
            selected_k_points = self.problem.points[chosen_k_indices]
            selected_k_df = pd.DataFrame(selected_k_points)
            selected_k_df.to_csv(os.path.join(RESULTS_DIR, f"top_{k}_from_external_unlabeled_500_Final.csv"), index=False)

            print(f"✅ Saved: top_{k}_from_external_unlabeled.csv")

 


        return totalrewards

    def generate_plot(self, df, total_positives,firstObsIndex,batch_size):
       
        plt.figure(figsize=(10, 6))
        plt.scatter(df["Step"], df["Percentage Discovered"], color='blue', label="Percentage Discovered")
        plt.axhline(y=100, color='red', linestyle='--', label="100% Discovered")
        plt.xlabel("Step")
        plt.ylabel("Percentage of `1`s Discovered")
        plt.title(f"Percentage of `1`s Discovered Over Steps (Total `1`s: {total_positives})")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(RESULTS_DIR, f"Beam_plot_firstObsIndex_{firstObsIndex}_batch_size_{batch_size}.png"))  # Save the plot as an image
        plt.show()        
            


    def show_problem(self):
       
        
        plt.gca().set_aspect('equal', adjustable='box')
        plt.scatter(self.problem.points[:, 0], self.problem.points[:, 1],
                    c=self.problem.labels_deterministic, s=20)
        path = "imgDirectory/"

        try:
            os.mkdir(path)
        except OSError as e:
            if e.errno == errno.EEXIST:
                print ("Directory %s already exists" % path)
            else:
                print ("Creation of the directory %s failed" % path)            
        else:
            print ("Successfully created the directory %s " % path)
        plt.pause(0.001)

    def add_points(self, x_index, y):
       

        if y == 0:
            plt.scatter(self.problem.points[x_index, 0],
                        self.problem.points[x_index, 1],
                        c='red', s=20)
        else:
            plt.scatter(self.problem.points[x_index, 0],
                        self.problem.points[x_index, 1],
                        c='green', s=20)
        fontP = FontProperties()
        fontP.set_size('xx-small')
        unobserved_nontarget = mpatches.Patch(color='#440154', label='unobserved non-target')
        unobserved_target = mpatches.Patch(color='#fde725', label='unobserved target')
        observed_nontarget  = mpatches.Patch(color='red', label='observed non-target')
        observed_target = mpatches.Patch(color='green', label='observed target')
        plt.legend(bbox_to_anchor=(1., 1),handles=[unobserved_nontarget,unobserved_target,observed_nontarget,observed_target],prop=fontP)

        plt.pause(0.001)
        filename = "imgDirectory/progressive"+str(self.iteration)+".png"
        plt.savefig(filename)


class BeamExperiment(object):


    def __init__(self, random=True):
        self.is_random = random

    def run(self, num_runs, budget):
        run_results = np.zeros((num_runs, 1))
        for run in range(num_runs):
            #TODO: make this work with new version of Beam objects
            run_results[run] = beam(self.is_random).run(budget)
        print("avg:", np.mean(run_results))
        return run_results
