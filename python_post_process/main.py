import plotter, mesh_reader
from controller import np
import controller
import datetime





def run_single_field(name, path, init, dust_size, start = 0, end = 3):
        solve = controller.manager(
            mesh_name=name,
            mesh_path=path,
            dust_size=dust_size,
            initial_state=init,
            t_start=start,
            t_end=end,
        )
        return solve
        
    
def run_evolving_field(name_template, mesh_path, init, dust_size, start=0, end=3, continue_to_the_end : bool = True):
        
        time = datetime.datetime.now()
        start_time = datetime.datetime.now().strftime("%m.%d.%y_%H_%M_%S") 
        with open(f'./python_post_process/logs/runLog_{start_time}.txt', 'w') as file:
            file.write(f'{start_time}: Started operations. \n')
            multi_step_solve = controller.multi_manager(mesh_template=name_template,
                                                            mesh_path=mesh_path,
                                                            dust_size=dust_size,
                                                            initial_state=init,
                                                            starttime=start,
                                                            endtime=end,
                                                            continue_to_the_end=continue_to_the_end)
            if multi_step_solve is not None:
            # Save the 'Times' array cleanly
                file.write("Times:\n")
                np.savetxt(file, multi_step_solve.t, delimiter=',')
                    
                # Save the 'y' array cleanly
                file.write("\ny:\n")
                np.savetxt(file, multi_step_solve.y, delimiter=',')
        return multi_step_solve

def generate_initial_conditions(a_start, a_end, a_step, c_start, c_end, c_step):
    a_values = np.arange(a_start, a_end + a_step / 2, a_step)
    c_values = np.arange(c_start, c_end + c_step / 2, c_step)

    return [
        np.array([a, 4.1, c, 0.0, 0.0, 0.0])
        for a in a_values
        for c in c_values
    ]

if __name__ == "__main__":
    print(datetime.datetime.now())
    solve = None
    multi_step_solve = None
    
    name_template = 'VV-full-plume-inboard-3D-he-massinflow-absorbingWall-hpc-template_*.vtk'
    mesh_path = 'python_post_process/VTK/'
    mesh_name_1 = 'VV-full-plume-inboard-3D-he-massinflow-absorbingWall-hpc-template_3000.vtk'

    #init_1 = np.array([-0.3, 4.1, -0.1, 0.0, 0.0, 0.0])

    init = generate_initial_conditions(-0.4, -0.1, 0.15, -0.3, 0.3, 0.3)
    

    dust_size = 10e-9

    
    #multi_step_solve = run_evolving_field(name_template, mesh_path, init_1, dust_size, start=0, end=3, continue_to_the_end = False)
    mesh = mesh_reader.MeshReader(path=mesh_path, name=mesh_name_1)
    mesh = mesh.mesh
    solutions = []

    for cond in init:
        part_solve = run_single_field(mesh_name_1, mesh_path, cond, dust_size, start=0, end=3)
        if part_solve is not None:
            #plotter.threeDSimpleVisualiser(solve, mesh)
            plotter.savePlot(part_solve, mesh, dust_size, init=cond, type = 'Single', time = (mesh_name_1.split('-')[-1]).split('_')[-1].split('.')[0])
            solutions.append(part_solve)
        if multi_step_solve is not None:
            plotter.threeDSimpleVisualiser(multi_step_solve, mesh)
            plotter.savePlot(multi_step_solve, mesh, dust_size, init=cond, type = 'poly')

    
    #solve = run_single_field(mesh_name_1, mesh_path, init_1, dust_size, start=0, end=3)
    if solve is not None:
        plotter.threeDPolyVisualiser([solve], mesh)
    if solutions != []:
        plotter.threeDPolyVisualiser(solutions, mesh)
    print(datetime.datetime.now())


    #data = plotter.analyze_dust_transport(solutions, diameter=dust_size, density=19300.0)
    #print(data)



