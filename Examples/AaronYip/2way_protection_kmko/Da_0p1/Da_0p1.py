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
conj_per_hour = 0.1
# Domain geometry and discretization
len_x = 80.0
len_y = 80.0
num_x = 16.0
num_y = 16.0
extend_elements = 2
dy = len_y/num_y
xtra_y = extend_elements/2*dy

# Cell growth rates (h-1)
mu_max_donor = 0.72 
mu_max_recip = 0.8
mu_max_recip2 = 0.8
mu_max_trans = mu_max_donor
mu_max_donor_std = 0.2
mu_max_recip_std = 0.2
mu_max_trans_std = 0.2

# Cell division thresholds (um)
l_donor = 4
l_recip = 4
l_recip2 = 4
l_trans = l_recip
l_donor_std = 1
l_recip_std = 1
l_trans_std = l_recip_std

# Growth variables (Kanamycin)
u0_km = 86                 #uM; 86 uM = 50 ug/mL for Kanamycin sulfate
V_max_km = 4031            #uM/h
K_km = 10                  #uM
D_km = 3.0*math.pow(10,6)  #um2/h
IC50_km = 3.7                  #uM

# Growth variables (Chloramphenicol)
u0_cm = 77                 #uM; 77 uM = 25 ug/mL for Chloramphenicol
V_max_cm = 3609             #uM/h
K_cm = 10                  #uM
D_cm = 3.0*math.pow(10,6)  #um2/h
IC50_cm = 5.94             #uM      

# Timing
sim_time = 36.0             #h
dt = 0.025                  #h
save_every = 10             #steps

# Tick death
antibiotic_ticks_max = 1/dt #hours to die

### Model inputs (END) ###
# 0 = km resistant, 1 = cm resistant, 2 = donor (sus), 3 = kmko (sus), 4 = cmR trans
cell_cols = {0:(0,1,0), 1:(0,0,1), 2:(1,0,0), 3:(0,0,1), 4:(1,0,1)} #RGB cell colours
cell_lens = {0:l_donor, 1:l_recip, 2:l_trans, 3:l_recip2, 4:l_trans} #target cell lengths
cell_growr = {0:mu_max_donor, 1:mu_max_recip, 2: mu_max_trans, 3:mu_max_recip2, 4:mu_max_trans} 
cell_growr_std = {0:mu_max_donor_std, 1: mu_max_recip_std, 2: mu_max_trans_std, 3:mu_max_recip_std, 4:mu_max_trans_std}
cell_lens_std = {0:l_donor_std, 1:l_recip_std, 2:l_trans_std, 3:l_recip_std, 4:l_trans_std}


def setup(sim):
    # Set biophysics, signalling, and regulation models
    sim.dt = dt

    biophys = CLBacterium(sim, jitter_z=False, max_planes=3, gamma=50, max_cells=30000, cgs_tol=1E-5, compNeighbours=True)
    
    # PDE Solver parameters:
    solverParams = dict(N_x = num_x, \
                        N_y = num_y, \
                        L_x = len_x, \
                        L_y = len_y, \
                        extend_elements = extend_elements, \
                        u0 = [u0_km, u0_cm], \
                        D = [D_km, D_cm], \
                        V_max = [V_max_km, V_max_cm], \
                        K = [K_km, K_cm], \
                        mesh_type = 'crossed', \
                        rel_tol = 1e-6, \
                        pickleSteps = save_every)

    regul = ModuleRegulator(sim, sim.moduleName)
    sim.init(biophys, regul, None, None, solverParams)
 
    # Define walls
    planeWeight = 0.9
    biophys.addPlane((0,0,0), (1,0,0), planeWeight)             # left side
    biophys.addPlane((len_x,0,0), (-1,0,0), planeWeight)        # right side
    biophys.addPlane((0,0,0), (0,1,0), planeWeight)             # bottom
 
    # Initialize cells
    uniform_seeding_2strains(sim, len_x, len_y, l_recip) #Add recips
    for i in range(5): #Add donors
        sim.addCell(cellType = 2, \
                    pos = (random.uniform(2.5, len_x), 1.5, 0), \
                    dir=(1, 0, 0)
                    )
    '''
    for i in range(40):
        sim.addCell(cellType = 0, \
                    pos = (random.uniform(0, len_x), random.uniform(0, len_y), 0), \
                    dir=(random.uniform(0, 1), random.uniform(0, 1), 0))
    for i in range(40):
        sim.addCell(cellType = 1, \
                    pos = (random.uniform(0, len_x), random.uniform(0, len_y), 0), \
                    dir=(random.uniform(0, 1), random.uniform(0, 1), 0))
                    
    for i in range(10):
        sim.addCell(cellType = 2, \
                pos = (random.uniform(0, len_x), random.uniform(0, len_y), 0), \
                dir=(random.uniform(0, 1), random.uniform(0, 1), 0))
    '''
    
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
    for (id, cell) in cells.items():
        if cell.pos[1] > (len_y): 
            cell.deathFlag = True
        if cell.antibiotic_tick > antibiotic_ticks_max:
            cell.deathFlag = True
            
        # Conjugation
        conj_freq = dt*conj_per_hour
        if cell.cellType == 2 or cell.cellType == 3 or cell.cellType == 4: #if a donor
            for index in cell.neighbours: #loop through all contacts
                recip = cells[index]
                rand_num = random.random()
                if recip.cellType == 0: #if a recipient
                    if rand_num < conj_freq:
                        recip.cellType = 3 #become transconjugant
                        recip.color = (1.0,1.0,0)
                if recip.cellType == 1: #if a recipient
                    if rand_num < conj_freq:
                        recip.cellType = 4 #become transconjugant
                        recip.color = (1.0,0,1.0)    
                # Exit the neighbour search loop if conjugation occurred      
                if rand_num < conj_freq:
                    break
        
        # Division            
        if cell.volume > cell.targetVol and cell.deathFlag == False:
            cell.divideFlag = True
                         
            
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
    centers2 = []
    centers3 = []
    centers4 = []
    vols0 = []
    vols1 = []
    vols2 = []
    vols3 = []
    vols4 = []
    
    # Create lists of centers and volumes from cellStates 
    # This really exampmle really highlights the need to do this in a loop...  
    for cell in cells.values():
        vol_calc = cell.length*2*cell.radius + math.pi*cell.radius**2 #cell area
        if cell.cellType == 0:
            centers0.append(cell.pos)
            vols0.append(vol_calc)
        if cell.cellType == 1:
            centers1.append(cell.pos)
            vols1.append(vol_calc)
        if cell.cellType == 2:
            centers2.append(cell.pos)
            vols2.append(vol_calc)
        if cell.cellType == 3:
            centers3.append(cell.pos)
            vols3.append(vol_calc)
        if cell.cellType == 4:
            centers4.append(cell.pos)
            vols4.append(vol_calc)
                
    # Convert to numpy.array (required to work with FEniCS)
    centers0 = numpy.array(centers0)
    vols0 = numpy.array(vols0)
    centers1 = numpy.array(centers1)
    vols1 = numpy.array(vols1)   
    centers2 = numpy.array(centers2)
    vols2 = numpy.array(vols2)   
    centers3 = numpy.array(centers3)
    vols3 = numpy.array(vols3)   
    centers4 = numpy.array(centers4)
    vols4 = numpy.array(vols4)   
    centers = [centers0, centers1, centers2, centers3, centers4]
    vols = [vols0, vols1, vols2, vols3, vols4]
    
    
    # Obtain fields at cell centers for each cell type
    u_localA, u_localB = sim.solver.SolvePDE(centers, vols, filename, directory, sim.stepNum)

    # Filter through the cellStates based on cellType       
    cellType0_dict = {}
    cellType1_dict = {}
    cellType2_dict = {}
    cellType3_dict = {}
    cellType4_dict = {}
    for cell, state in cells.items():
        if state.cellType == 0:
            cellType0_dict[cell] = state
        elif state.cellType == 1:
            cellType1_dict[cell] = state
        elif state.cellType == 2:
            cellType2_dict[cell] = state
        elif state.cellType == 3:
            cellType3_dict[cell] = state
        else:
            cellType4_dict[cell] = state
    
    # Assign growth rates to susceptible cells
    #       A   B
    # 0 = Km^R, Cm^S; KmR cells
    # 1 = Km^S, Cm^R; CmR cells
    # 2 = Km^S, Cm^S; donors
    # 3 = Km^S, Cm^S; KmR trans (target)
    # 4 = Km^S, Cm^R; CmR trans
    # u_local = [(u_local_type0), ...]
    for i, cell in enumerate(cellType0_dict.values()):
        u_this = u_localB[0][i]*u0_cm
        cell.growthRate = cell.mu_max/(1 + (u_this/IC50_cm))
        antibiotic_tick(cell, u_this, IC50_cm)
        
    for i, cell in enumerate(cellType1_dict.values()):
        u_this = u_localA[1][i]*u0_km
        cell.growthRate = cell.mu_max/(1 + (u_this/IC50_km))
        antibiotic_tick(cell, u_this, IC50_km)

    for i, cell in enumerate(cellType2_dict.values()):
        u_this_A = u_localA[2][i]*u0_km 
        u_this_B = u_localB[2][i]*u0_cm
        cell.growthRate = cell.mu_max/(1 + (u_this_A/IC50_km))/(1 + (u_this_B/IC50_cm))
        antibiotic_tick(cell, u_this_A, IC50_km)
        antibiotic_tick(cell, u_this_B, IC50_cm)

    for i, cell in enumerate(cellType3_dict.values()):
        u_this_A = u_localA[3][i]*u0_km 
        u_this_B = u_localB[3][i]*u0_cm
        cell.growthRate = cell.mu_max/(1 + (u_this_A/IC50_km))/(1 + (u_this_B/IC50_cm))
        antibiotic_tick(cell, u_this_A, IC50_km)
        antibiotic_tick(cell, u_this_B, IC50_cm)
        
    for i, cell in enumerate(cellType4_dict.values()):
        u_this = u_localA[4][i]*u0_cm
        cell.growthRate = cell.mu_max/(1 + (u_this/IC50_km))
        antibiotic_tick(cell, u_this, IC50_km)

def divide(parent, d1, d2):
    # Specify target cell size that triggers cell division
    d1.targetVol = random.gauss(cell_lens[parent.cellType], cell_lens_std[parent.cellType]) 
    d2.targetVol = random.gauss(cell_lens[parent.cellType], cell_lens_std[parent.cellType])

def antibiotic_tick(cell, u, IC50):
    if u > 2*IC50:
        cell.antibiotic_tick += 1
    else:
        cell.antibiotic_tick = min(0, cell.antibiotic_tick - 0.25)    
    
def kill(cell):
    """
    This function specifies how to change a cell's state when it dies.
    """ 
    # define what happens to a cell's state when it dies
    cell.growthRate = 0.0       # dead cells can't grow any more
    cell.divideFlag = False     # dead cells can't divide
    
def random_seeding(sim, n_cells, cellType, len_x, len_y):
    for i in range(n_cells):
        sim.addCell(cellType = cellType, \
                    pos = (random.uniform(0, len_x), random.uniform(0, len_y), 0), \
                    dir=(random.uniform(0, 1), random.uniform(0, 1), 0)
                    )

def uniform_seeding_2strains(sim, len_x, len_y, cell_len, cell_rad=0.5):
    """
    Seeds cells with a uniform position and orientation along the bottom of the simulation.
    cellTypes are distributed randomly, but the fraction will always be the same.
    """
    L = cell_len + 2*cell_rad
    n_cells = len_x/L
    strains = [0, 1] #cellTypes to seed
    fracs = [0.5, 0.5] #Population fraction
    
    # Populate bottom of domain
    type_counter = [0]*len(strains)
    i = 0
    while i < round(n_cells):
        cellType = random.choice(strains)
        if type_counter[cellType] < round(n_cells*fracs[cellType]):
            sim.addCell(cellType = cellType, \
                        pos = (L/2 + L*i, cell_rad, 0), \
                        dir=(1, 0, 0)
                        )
            type_counter[cellType] += 1
            i += 1
        else: #population for the cellType is maxed out; prevent adding more of cellType
            strains.remove(cellType)
        
        
    
