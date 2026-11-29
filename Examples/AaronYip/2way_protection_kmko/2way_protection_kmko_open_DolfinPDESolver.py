'''
This is the solver for the concentration of antibiotics in an open microfluidic chamber, where cellType1 degrades the antibiotic field.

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

'''

from dolfin import *
import matplotlib.pyplot as plt
import numpy
import math

class DolfinSolver:
    
    def __init__(self, solverParams):
        """ 
        Initialise the dolfin solver using a dictionary of params.
        """
        # extend domain to prevent cells from exiting
        extend_elements = solverParams['extend_elements'] 
        extend_length_y = solverParams['L_y']/solverParams['N_y']*extend_elements
        
        # extract fixed params from params dictionary
        self.N_x = int(solverParams['N_x'])
        self.N_y = int(solverParams['N_y']) + extend_elements
        self.L_x = solverParams['L_x'] 
        self.L_y = solverParams['L_y'] + extend_length_y
        self.D_km = solverParams['D'][0]
        self.D_cm = solverParams['D'][1]
        self.u0_km = solverParams['u0'][0]
        self.u0_cm = solverParams['u0'][1]
        self.V_max_km = solverParams['V_max'][0]
        self.V_max_cm = solverParams['V_max'][1]
        self.K_km = solverParams['K'][0]
        self.K_cm = solverParams['K'][1]
        
        self.mesh_type = solverParams['mesh_type']
        self.rel_tol = solverParams['rel_tol']
        self.pickleSteps = solverParams['pickleSteps']

        self.zeroGradient = Constant(0.0) #use this for zeroGradient BCs
        
        # some attributes that we'll update on the fly: set them to None for now
        self.boundaryCondition = None
        self.mesh = None
        self.V = None
        self.solution = None
        
        
    def SolvePDE(self, centers, areas, filename, dir, stepNum=0):    
        """
        High-level function to be called during the simulation.
        For 1-way protection, provide centers and areas of resistant population       
        """
        global L_y
        global L_x
        global N_x
        global N_y
        global vol_frac_0
        global vol_frac_1
        
        L_x = self.L_x
        L_y = self.L_y
        N_x = self.N_x
        N_y = self.N_y
        
        self.SetMesh()
        self.V = VectorFunctionSpace(self.mesh, "CG", 1, 2)
        
        # choose boundary conditions
        self.set_bcs()  
              
        # Evaluation of volume fraction for each strain
        # Cannot concatenate empty np array to 2d-array
        try:
            centers_cmr = numpy.concatenate((centers[1], centers[4]))
            areas_cmr = numpy.concatenate((areas[1], areas[4]))
        except:
            centers_cmr = centers[1]
            areas_cmr = areas[1]
   
        vol_frac_0 = self.GetVolFracs2D(centers[0], areas[0])    
        vol_frac_1 = self.GetVolFracs2D(centers_cmr, areas_cmr)    
                               
        # call a solver and save the solution
        set_log_active(False)
        set_log_level(20) #INFO=20, ERROR=40, #CRITICAL=50
        field_A, field_B = self.NewtonIterator()
        if stepNum % self.pickleSteps == 0:
            self.WriteFieldToFile(filename+'/A_field-'+'step-%05i.pvd' % stepNum, field_A)
            self.WriteFieldToFile(filename+'/B_field-'+'step-%05i.pvd' % stepNum, field_B)
            '''
            # Export a meshfile showing element occupancies (for testing purposes)
            G = self.VolumeFractionOnElementsA()
            g = Function(self.V, name = "Volume fraction A")
            g.interpolate(G)
            self.WriteFieldToFile(dir+filename+'_VolFracsA'+'.pvd', g)
            '''
            
        # interpolate solution to cell centres
        # Remove if statements for cleanest (but not most efficient version)
        u_localA = [[0]]*len(centers)
        u_localB = [[0]]*len(centers)
        for i in range(len(centers)):
            u_localA[i] = self.InterpolateToCenters2D(centers[i], field_A)
            u_localB[i] = self.InterpolateToCenters2D(centers[i], field_B)
        return u_localA, u_localB
        
        
    def SetMesh(self):
        '''
        SetMesh defines a rectangular mesh starting from (0,0). 
        Length and number of computational cells are defined in the CellModeller simulation. 
        '''    
        mesh_type = self.mesh_type
        self.mesh = RectangleMesh(Point(0.0,0.0), Point(self.L_x,self.L_y), self.N_x, self.N_y, mesh_type)
        
    
    def set_bcs(self):
        '''
        Initialise boundary conditions on the mesh.
        '''
        tbc = TopDirichletBoundary()
        bbc = BotDirichletBoundary()

        bc0A = DirichletBC(self.V.split()[0], Constant(1.0), tbc)
        bc0B = DirichletBC(self.V.split()[1], Constant(1.0), tbc)
        bc1A = DirichletBC(self.V.split()[0], Constant(1.0), bbc)
        bc1B = DirichletBC(self.V.split()[1], Constant(1.0), bbc)
        bc = [bc0A, bc0B, bc1A, bc1B]
        
        self.boundaryCondition = bc
                     
        
    def NewtonIterator(self):
        """
        A Newton iterator for solving non-linear problems.
        /!\ Assumes that function space (V), boundaryCondition, vol_fracs are up-to-date.
        """
        Da_reciprocal_km = Constant(self.D_km*self.u0_km/self.V_max_km/((self.L_y/2)**2))
        Da_reciprocal_cm = Constant(self.D_cm*self.u0_cm/self.V_max_cm/((self.L_y/2)**2))
        K_km = Constant(self.K_km/self.u0_km)
        K_cm = Constant(self.K_cm/self.u0_cm)
               
        # Define variational problem       
        W = Function(self.V)
        phi = TestFunction(self.V)
        u, v = split(W) #solution fields
        p, q = split(phi) #test functions

        #This formulation depends on the governing equation
        a0 = Da_reciprocal_km*dot(grad(u), grad(p))*dx
        L0 = self.SourceTermA(u, K_km)*p*dx - self.zeroGradient*p*ds #antibiotic degradation
        F0 = a0 - L0
        
        a1 = Da_reciprocal_cm*dot(grad(v), grad(q))*dx
        L1 = self.SourceTermB(v, K_cm)*q*dx - self.zeroGradient*q*ds
        F1 = a1 - L1
        
        F = F0 + F1
        
        # Call built-in Newton solver
        # Residual seems ~10e-3
        solve(F == 0, W, self.boundaryCondition, solver_parameters={"newton_solver":{"relative_tolerance":self.rel_tol, "convergence_criterion":"incremental", "linear_solver":"lu", "maximum_iterations":500}})         
        self.solution = W.split()  
        
        '''
         # Call built-in Newton solver
        solve(F == 0, W, self.boundaryCondition, solver_parameters={"newton_solver":{"relative_tolerance":self.rel_tol,
                                    "convergence_criterion":"incremental",
                                    "linear_solver":"lu",
                                    "maximum_iterations":500}})      #MAJ  
        '''
        
        field_A = W.split()[0]
        field_B = W.split()[1]
        
        field_A.rename('speciesA','description of speciesA')
        field_B.rename('speciesB','description of speciesB')
        
        return field_A, field_B
        
    def SourceTermA(self, u, K):
        return -1*VolumeFractionA()*u/(u + K)
        
    def SourceTermB(self, u, K):
        return -1*VolumeFractionB()*u/(u + K)
        
    def GetVolFracsCrossMesh(self, centers, vols):
        """
        Create a global list of the cell volume fractions in mesh elements.
        Assumes that self.mesh is up to date.
        'Volumes' are equivalent to areas in 2D.
        /!\ Exports the array vol_fracs as a global array, for use by VolumeFraction.
        """
        global L_y, N_y

        # assign elements of cells
        elements = self.AssignElementsToDataCrossMesh(centers)
        
        # need to define volume fraction for every element in the mesh
        # (not just the canonical elements for counting)
        num_elements = self.mesh.num_cells()

        # sum cell volumes over each element
        a = (self.L_x*L_y) / (4.0*float(self.N_x)*float(N_y))
        vol_fracs = numpy.bincount(elements,vols,num_elements) / a
        return vol_fracs
        
    def AssignElementsToDataCrossMesh(self, centers):
        """
        Sort cell centres into their respective mesh elements.
        """
        N = centers.shape[0]
        elements = numpy.zeros((N), numpy.int32)
        for i in range(0,N):
            point = centers[i]
            elements[i] = self.GetElementIndexCrossMesh(point)
            
        return elements
        
        
    def GetElementIndexCrossMesh(self, point):
        """
        Get tetrahedron and cube indices and calculate global element index.
        """
        [s, sqOrigin] = self.GetSquareIndex(point)
        t = self.GetTriangleIndexCrossMesh(point,sqOrigin)
        
        return t + 4*s
        
        
    def GetSquareIndex(self, Point):
        """
        Given mesh dimensions, assign which square a point is in.
        /!\ Assumes L_y and N_y are supplied as global variables.
        """
        global L_y, N_y
        
        p_x = Point[0]; p_y = Point[1]
        p = int(numpy.floor(p_x*self.N_x / float(self.L_x)))          # index along x
        q = int(numpy.floor(p_y*N_y / float(L_y)))           # index along y

        s = p + q*self.N_x                                             # global index of this square
        sqOrigin = [p*self.L_x / float(self.N_x),\
                    q*L_y / float(N_y)]                        # coordinates of this square's origin                
        
        return int(s), sqOrigin
        
        
    def GetTriangleIndexCrossMesh(self, Point, Origin):
        """
        Given mesh square, assign which triangle a point is in.
        /!\ Assumes that we're using a crossed rectilinear mesh.
        /!\ Assumes L_y and N_y are supplied as global variables.
        """
        global L_y, N_y
        
        p_x = Point[0]; p_y = Point[1]
        a_x = Origin[0]; a_y = Origin[1]
        dx = p_x - a_x
        dy = p_y - a_y
        hx = self.L_x / self.N_x
        hy = L_y / N_y
        gr = hy / hx; 
        
        return 1*(dy-gr*dx>0) + 2*(dy+gr*dx-hy>0);
        
        
    def InterpolateToCenters2D(self, centers, u):
        """
        Interpolate a solution object u onto a list of cell coordinates
        """
        data_t = tuple(map(tuple, centers)) # Convert to tuple format
        u_local = numpy.zeros(len(data_t),dtype=numpy.float64)  # preallocate solution array
        for i in range(len(data_t)):  # loop over all cells
            u_local[i] = numpy.maximum(u(data_t[i][0:2]), 0.0) # extrapolate solution value at cell centre; 
        return u_local   
        
        
    def GetVolFracs2D(self, centers, vols):
        """
        Create a global list of the cell volume fractions in mesh elements.
        Assumes that self.mesh and self.h are up-to-date.
        'Volumes' are equivalent to areas in 2D.
        NOTE: this is pretty slow for >1000 cells, so I've written GetVolFracsCrossMechs as a faster alternative.
        """
        # assign elements of cells
        elements = self.AssignElementsToData2D(centers)
    
        # compute element volumes
        num_elements = self.mesh.num_cells()
        element_vols = numpy.zeros((num_elements,)) 
        for i in range(0,num_elements):
            element_vols[i] = Cell(self.mesh,i).volume()
        
        # Here, we need to:
        #  >  define volume fraction for every element in the mesh
        #  >  normalise volume totals by mesh element volumes
        binned_vol_fracs = numpy.bincount(elements,vols,num_elements)
        vol_fracs = numpy.divide(binned_vol_fracs, element_vols)
        return vol_fracs

    def AssignElementsToData2D(self, centers):
        """
        Modified cell assignment function using the mesh cell 'collides' method.
        Unlike ASSIGNELEMENTSTODATA2D, this will work on unstructured [2D] meshes.
        """
        N = centers.shape[0]
        elements = numpy.zeros((N), numpy.int32)
    
        for i in range(0,N):
            for j in range(0,self.mesh.num_cells()):
                if Cell(self.mesh, j).collides(Point(float(centers[i][0]),\
                                                     float(centers[i][1]),\
                                                     0)):
                    elements[i] = j
                    break
        return elements
         

    def WriteFieldToFile(self, filename, u):
        '''
        Export the PDE solution as a pvd mesh.
        '''
        print('Writing fields...') 
        File(filename) << u
        print('Done.') 
        
    def VolumeFractionOnElementsA(self):       
        return VolumeFractionA()      
        
    def VolumeFractionOnElementsB(self):       
        return VolumeFractionB()      
        
'''
Supporting classes
'''

class VolumeFractionA(UserExpression):
    """
    Supporting class defining element-wise volume fraction function
    """
    def eval_cell(self, value, x, ufc_cell):
        """
        Evaluate the cell volume fraction for this mesh element.
        """
        global vol_frac_A
        value[0] = min(vol_frac_0[ufc_cell.index], 1.0) #Vol frac cannot exceed 1
        
    def value_shape(self):
        return ()
        
class VolumeFractionB(UserExpression):
    """
    Supporting class defining element-wise volume fraction function
    """
    def eval_cell(self, value, x, ufc_cell):
        """
        Evaluate the cell volume fraction for this mesh element.
        """
        global vol_frac_B
        value[0] = min(vol_frac_1[ufc_cell.index], 1.0) #Vol frac cannot exceed 1
        
    def value_shape(self):
        return ()
        
class TopDirichletBoundary(SubDomain):
    def inside(self, x, on_boundary):
        global L_y
        return bool(near(x[1], L_y) and on_boundary)
        
        
class BotDirichletBoundary(SubDomain):
    def inside(self, x, on_boundary):
        global L_y
        return bool(near(x[1], 0) and on_boundary)
