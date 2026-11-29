'''
This is a demo simulation for a 2-strain commensalistic community. An antibiotic field is degraded by an antibiotic-resistant population of cells. The antibiotic inhibits growth of a susceptible population.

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

The PDESolver setup for this module is in 1way_protection_DolfinPDESolver.py.
'''

import random
from CellModeller.Regulation.ModuleRegulator import ModuleRegulator
from CellModeller.Biophysics.BacterialModels.CLBacterium import CLBacterium
from CellModeller.GUI import Renderers
import numpy
import math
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
mu_max_donor = 1.0 
mu_max_recip = 1.0
mu_max_trans = mu_max_donor
mu_max_donor_std = 0.2
mu_max_recip_std = 0.2
mu_max_trans_std = 0.2

# Cell division thresholds (um)
l_donor = 3.5
l_recip = 3.5
l_trans = l_recip
l_donor_std = 1
l_recip_std = 1
l_trans_std = l_recip_std

# Growth variables
# TODO: need to ensure solver converges when diffusive time scale << rxn time scale
# Maybe calculate dimensionless parameters and solve the dimensionless version of the equation?
sim_u0 = 86                 #uM; 86 uM = 50 ug/mL for Kanamycin sulfate
sim_V_max = 1000            #uM/h
sim_K = 0.1                 #uM
sim_D = 1.0*math.pow(10,5)  #um2/h
IC50 = 3.7                  #uM


#Conjugation parameters
conj_per_hour = 0.01          

# Timing
sim_time = 36.0             #h
dt = 0.025                  #h
save_every = 10             #steps

### Model inputs (END) ###
# 0 = donor, 1 = recipient (KmR), 2 = transconj
cell_cols = {0:(1.0,0,0), 1:(0,1.0,0), 2:(1.0,1.0,0)} #RGB cell colours
cell_lens = {0:l_donor, 1:l_recip, 2:l_trans} #target cell lengths
cell_growr = {0:mu_max_donor, 1:mu_max_recip, 2: mu_max_trans} 
cell_growr_std = {0:mu_max_donor_std, 1: mu_max_recip_std, 2: mu_max_trans_std}
cell_lens_std = {0:l_donor_std, 1:l_recip_std, 2:l_trans_std}


def setup(sim):
    # Set biophysics, signalling, and regulation models
    sim.dt = dt

    biophys = CLBacterium(sim, jitter_z=False, max_planes=2, gamma=10, max_cells=10000, cgs_tol=1E-5, compNeighbours=True)
    
    # PDE Solver parameters:
    solverParams = dict(N_x = num_x, \
                        N_y = num_y, \
                        L_x = len_x, \
                        L_y = len_y, \
                        extend_elements = extend_elements, \
                        u0 = sim_u0, \
                        D = sim_D, \
                        V_max = sim_V_max, \
                        K = sim_K, \
                        mesh_type = 'crossed', \
                        rel_tol = 1e-5, \
                        pickleSteps = save_every)

    regul = ModuleRegulator(sim, sim.moduleName)
    sim.init(biophys, regul, None, None, solverParams)
 
    # Define walls
    planeWeight = 1.0
    biophys.addPlane((0,0,0), (1,0,0), planeWeight)             # left side
    biophys.addPlane((len_x,0,0), (-1,0,0), planeWeight)         # right side
 
    # Specify the initial cell and its location in the simulation
    for i in range(round(initial_cells*donor_frac)):
        sim.addCell(cellType = 0, \
                    pos = (random.uniform(0, len_x), random.uniform(xtra_y, len_y + xtra_y), 0), \
                    dir=(random.uniform(0, 1), random.uniform(0, 1), 0))
    for i in range(round(initial_cells*(1 - donor_frac))):
        sim.addCell(cellType = 1, \
                    pos = (random.uniform(0, len_x), random.uniform(xtra_y, len_y + xtra_y), 0), \
                    dir=(random.uniform(0, 1), random.uniform(0, 1), 0))
    
    # Add some objects to draw the models
    therenderer = Renderers.GLBacteriumRenderer(sim)
    sim.addRenderer(therenderer)
    sim.pickleSteps = save_every
    

def init(cell):
    # Specify mean and distribution of initial cell size
    cell.targetVol = random.gauss(cell_lens[cell.cellType], cell_lens_std[cell.cellType])
    # Specify growth rate of cells
    cell.growthRate = random.gauss(cell_growr[cell.cellType], cell_growr_std[cell.cellType])
    cell.mu_max = cell.growthRate
    cell.color = cell_cols[cell.cellType]
    

def update(cells): 
    # Iterate through each cell; remove cells exiting open boundaries; flag cells for division;
    conj_freq = dt*conj_per_hour
    for (id, cell) in cells.items():
        if cell.pos[1] > (len_y + xtra_y - 3.5) or cell.pos[1] < (0 + xtra_y + 3.5): 
            cell.deathFlag = True
        if cell.volume > cell.targetVol and cell.deathFlag == False:
            cell.divideFlag = True
        
        # Conjugation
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
                                      
            
def solvePDEandGrowth(sim,cells):
    '''
    The algorithm is as follows:  
        get cell centers and volumes
        call PDE solver; return field u_local 
        update growthrates for each cell based on their u_local
    '''

    filename = os.path.join(sim.outputDirPath, 'step-%05i.pvd' % sim.stepNum)
    directory = ""
    centers0 = []
    centers1 = []
    centers2 = []
    vols0 = []
    vols1 = []
    vols2 = []
    
    # Create lists of centers and volumes from cellStates   
    for cell in cells.values():
        vol_calc = cell.length*2*cell.radius + 3.141592**cell.radius #cell area
        if cell.cellType == 0:
            centers0.append(cell.pos)
            vols0.append(vol_calc)
        if cell.cellType == 1:
            centers1.append(cell.pos)
            vols1.append(vol_calc)
        if cell.cellType == 2:
            centers2.append(cell.pos)
            vols2.append(vol_calc)
                
    # Convert to numpy.array (required to work with FEniCS)
    centers0 = numpy.array(centers0)
    vols0 = numpy.array(vols0)
    centers1 = numpy.array(centers1)
    vols1 = numpy.array(vols1)   
    centers2 = numpy.array(centers2)
    vols2 = numpy.array(vols2)   
    centers = [centers0, centers1, centers2]
    vols = [vols0, vols1, vols2]
    
    # Obtain fields at cell centers for each cell type
    u_local = sim.solver.SolvePDE(centers, vols, filename, directory, sim.stepNum)
    u_local0 = u_local[0]
    u_local1 = u_local[1]
    u_local2 = u_local[2]

    # Filter through the cellStates based on cellType       
    cellType0_dict = {}
    cellType2_dict = {}
    for cell, state in cells.items():
        if state.cellType == 0:
            cellType0_dict[cell] = state
        elif state.cellType == 2:
            cellType2_dict[cell] = state
    
    # Assign growth rates to susceptible cells
    for i, cell in enumerate(cellType0_dict.values()):
        u_this = u_local0[i]*sim_u0
        cell.growthRate = cell.mu_max/(1 + (u_this/IC50))
        
    for i, cell in enumerate(cellType2_dict.values()):
        u_this = u_local2[i]*sim_u0
        cell.growthRate = cell.mu_max/(1 + (u_this/IC50))


def divide(parent, d1, d2):
    # Specify target cell size that triggers cell division
    d1.targetVol = random.gauss(cell_lens[parent.cellType], cell_lens_std[parent.cellType])
    d2.targetVol = random.gauss(cell_lens[parent.cellType], cell_lens_std[parent.cellType])
    
    
def kill(cell):
    """
    This function specifies how to change a cell's state when it dies.
    """ 
    # define what happens to a cell's state when it dies
    cell.growthRate = 0.0       # dead cells can't grow any more
    cell.divideFlag = False     # dead cells can't divide
