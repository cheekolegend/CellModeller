'''
This is a demo simulation for a 2-strain mutualistic community. An antibiotic field is degraded by an antibiotic-resistant population of cells. The antibiotic inhibits growth of a susceptible population.

The antibiotic field u is calculated based on the species transport equation, where du/dt and advection are neglected:

D*laplace(u) = -V_max*u*VolumeFraction()/(u+Km)

This model is valid if cell growth is the limiting time scale. The antibiotic field can be calculated separately to a pseudo steady-state.
The volume fraction is computed based on the cell center (i.e. a point within a mesh element). The element size must be >= the length scale of a bacterium.

The geometry is as follows:

|--------------open-----------------|
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|                                   |
|--------------open-----------------|

In the solver, the domain is extended by two elements to ensure that cells do not touch the boundary elements.
Bacteria on the open boundary elements will make the solver fail as we will be placing a source term into elements with Dirichlet BCs, causing a very steep gradient that the solver cannot handle.

The dolfin solver is based on the work of William P.J. Smith: Proceedings of the National Academy of Sciences Jan 2017, 114 (3) E280-E286; DOI: 10.1073/pnas.1613007114
Github: https://github.com/WilliamPJSmith
'''

import random
from CellModeller.Regulation.ModuleRegulator import ModuleRegulator
from CellModeller.Biophysics.BacterialModels.CLBacterium import CLBacterium
from CellModeller.GUI import Renderers
import numpy
import math
from scipy.stats import lognorm
import os #needed for outputting files in PDEsolver

### Model inputs (START) ###

# Domain geometry and discretization
len_x = 80.0
len_y = 80.0
num_x = 10.0
num_y = 10.0
extend_elements = 2
dy = len_y/num_y
xtra_y = extend_elements/2*dy

# Number of initial cells
initial_cells = 80
donor_frac = 0.67

# Cell growth rates (h-1)
loc_mu = -0.27
std_mu = 0.34
scale_mu = 1.12 #mean = log(scale)
mu_max_kmr= scale_mu 
mu_max_cmr = scale_mu
mu_max_kmr_std = std_mu
mu_max_cmr_std = std_mu

# Cell division thresholds (um)
loc_l = -0.95
std_l = 0.34
scale_l = 4.70
l_kmr = scale_l
l_cmr = scale_l
l_kmr_std = std_l
l_cmr_std = std_l

# Growth variables (Kanamycin)
u0_km = 86                 #uM; 86 uM = 50 ug/mL for Kanamycin sulfate
V_max_km = 1000            #uM/h
K_km = 0.1                 #uM
D_km = 1.0*math.pow(10,5)  #um2/h
IC50_km = 3.7                  #uM

# Growth variables (Chloramphenicol)
u0_cm = 77                 #uM; 77 uM = 25 ug/mL for Chloramphenicol
V_max_cm = 100             #uM/h
K_cm = 0.1                 #uM
D_cm = 1.0*math.pow(10,5)  #um2/h
IC50_cm =  5.94            #uM      

# Timing
sim_time = 36.0             #h
dt = 0.025                  #h
save_every = 10             #steps

### Model inputs (END) ###
# 0 = km resistant, 1 = cm resistant
cell_cols = {0: (1.0,0,0), 1: (0,1.0,0)} #RGB cell colours
cell_lens = {0: l_kmr, 1: l_cmr} #target cell lengths
cell_lens_std = {0: l_kmr_std, 1: l_cmr_std}
cell_lens_loc = {0: loc_l, 1: loc_l}
cell_growr = {0: mu_max_kmr, 1: mu_max_cmr} 
cell_growr_std = {0: mu_max_kmr_std, 1: mu_max_cmr_std} 
cell_growr_loc = {0: loc_mu, 1: loc_mu}


def setup(sim):
    # Set biophysics, signalling, and regulation models
    sim.dt = dt

    biophys = CLBacterium(sim, jitter_z=False, max_planes=2, gamma=100, max_cells=10000, cgs_tol=1E-5, compNeighbours=True)
    
    # PDE Solver parameters:
    solverParams = dict(N_x = num_x, \
                        N_y = num_y, \
                        L_x = len_x, \
                        L_y = len_y, \
                        extend_elements = extend_elements, \
                        u0 = [u0_km, u0_cm], \
                        D = [D_km, u0_cm], \
                        V_max = [V_max_km, V_max_cm], \
                        K = [K_km, K_cm], \
                        mesh_type = 'crossed', \
                        rel_tol = 1e-5, \
                        pickleSteps = save_every)

    regul = ModuleRegulator(sim, sim.moduleName)
    sim.init(biophys, regul, None, None, solverParams)
 
    # Define walls
    planeWeight = 1.0
    biophys.addPlane((0,0,0), (1,0,0), planeWeight)             # left side
    biophys.addPlane((len_x,0,0), (-1,0,0), planeWeight)        # right side
 
    # Specify the initial cell and its location in the simulation
    for i in range(40):
        sim.addCell(cellType = 0, \
                    pos = (random.uniform(0, len_x), random.uniform(xtra_y, len_y + xtra_y), 0), \
                    dir=(random.uniform(0, 1), random.uniform(0, 1), 0))
    for i in range(40):
        sim.addCell(cellType = 1, \
                    pos = (random.uniform(0, len_x), random.uniform(xtra_y, len_y + xtra_y), 0), \
                    dir=(random.uniform(0, 1), random.uniform(0, 1), 0))
    
    # Add some objects to draw the models
    therenderer = Renderers.GLBacteriumRenderer(sim)
    sim.addRenderer(therenderer)
    sim.pickleSteps = save_every
    

def init(cell):
    # Specify mean and distribution of initial cell size
    cell.targetVol = lognorm.rvs(
                                 cell_lens_std[cell.cellType],  
                                 loc = cell_lens_loc[cell.cellType], 
                                 scale = cell_lens[cell.cellType] 
                                 )
    # Specify growth rate of cells
    cell.growthRate = lognorm.rvs(
                                 cell_growr_std[cell.cellType],  
                                 loc = cell_growr_loc[cell.cellType], 
                                 scale = cell_growr[cell.cellType] 
                                 )
    cell.mu_max = cell.growthRate
    cell.color = cell_cols[cell.cellType]
    

def update(cells): 
    # Iterate through each cell; remove cells exiting open boundaries; flag cells for division;
    for (id, cell) in cells.items():
        if cell.pos[1] > (len_y + xtra_y - 3.5) or cell.pos[1] < (0 + xtra_y + 3.5): 
            cell.deathFlag = True
        if cell.volume > cell.targetVol and cell.deathFlag == False:
            cell.divideFlag = True
        
        '''
        # Conjugation
        conj_freq = dt*conj_per_hour
        if cell.cellType == 0 or cell.cellType == 2: #if a cell is a donor or transconjugant
            for index in cell.neighbours: #loop through all contacts
                recip = cells[index]
                rand_num = random.random()
                if recip.cellType == 1: #if a recipient
                    if rand_num < conj_freq:
                        recip.cellType = 2 #become transconjugant
                        recip.color = (1.0,1.0,0)
                # Exit the neighbour search loop if conjugation occurred      
                if rand_num < conj_freq:
                    break
        '''
                                      
            
def solvePDEandGrowth(sim,cells):
    '''
    The algorithm is as follows:  
        get cell centers and volumes
        call PDE solver; return field u_local 
        update growthrates for each cell based on their u_local
    '''

    filename = os.path.join(sim.outputDirPath)
    directory = ""
    centers0 = []
    centers1 = []
    vols0 = []
    vols1 = []
    
    # Create lists of centers and volumes from cellStates   
    for cell in cells.values():
        vol_calc = cell.length*2*cell.radius + 3.141592**cell.radius #cell area
        if cell.cellType == 0:
            centers0.append(cell.pos)
            vols0.append(vol_calc)
        if cell.cellType == 1:
            centers1.append(cell.pos)
            vols1.append(vol_calc)
                
    # Convert to numpy.array (required to work with FEniCS)
    centers0 = numpy.array(centers0)
    vols0 = numpy.array(vols0)
    centers1 = numpy.array(centers1)
    vols1 = numpy.array(vols1)   
    centers = [centers0, centers1]
    vols = [vols0, vols1]
    
    # Obtain fields at cell centers for each cell type
    u_local = sim.solver.SolvePDE(centers, vols, filename, directory, sim.stepNum)
    u_local0_B = u_local[0]
    u_local1_A = u_local[1]

    # Filter through the cellStates based on cellType       
    cellType0_dict = {}
    cellType1_dict = {}
    for cell, state in cells.items():
        if state.cellType == 0:
            cellType0_dict[cell] = state
        elif state.cellType == 2:
            cellType1_dict[cell] = state
    
    # Assign growth rates to susceptible cells
    for i, cell in enumerate(cellType0_dict.values()):
        u_this = u_local0_B[i]*u0_cm
        cell.growthRate = cell.mu_max/(1 + (u_this/IC50_cm))
        
    for i, cell in enumerate(cellType1_dict.values()):
        u_this = u_local1_A[i]*u0_km
        cell.growthRate = cell.mu_max/(1 + (u_this/IC50_km))


def divide(parent, d1, d2):
    # Specify target cell size that triggers cell division
    
    d1.targetVol = lognorm.rvs(
                               cell_lens_std[parent.cellType],  
                               loc = cell_lens_loc[parent.cellType], 
                               scale = cell_lens[parent.cellType] 
                               )
    d2.targetVol = lognorm.rvs(
                               cell_lens_std[parent.cellType], 
                               loc = cell_lens_loc[parent.cellType],
                               scale = cell_lens[parent.cellType] 
                               )
    
    
def kill(cell):
    """
    This function specifies how to change a cell's state when it dies.
    """ 
    # define what happens to a cell's state when it dies
    cell.growthRate = 0.0       # dead cells can't grow any more
    cell.divideFlag = False     # dead cells can't divide
   
