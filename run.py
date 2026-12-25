from BEAM.Beam import beam
import time

start_time = time.time()
learner = beam(visual=False,jitter=False,random=False,utility = 3, do_pruning = True)
learner.run(51,2) #choose the batch size here is 2
print("--- %s seconds ---" % (time.time() - start_time))
