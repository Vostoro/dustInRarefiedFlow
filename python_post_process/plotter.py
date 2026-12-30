from typing import List

from matplotlib import pyplot as plt
import numpy as np
import pyvista as pv
from types import SimpleNamespace

def twoDSimpleVisualiser(solution, mesh):
    '''
    Plotting function, plots particle trajectory projections at 3 porjections: xy, xz, yz, as well as time-dependance of each coordinates 
    sol : SimpleNamespace
        An object, that has two pairs: time under key t, and state ([position, velocity]) under key y
    mesh : PolyData
        Dataset consisting of the mesh of the 3-d model in which to plot the trajectory 
    '''
    print('Plotting start')
    x_traj = solution.y[0]
    y_traj = solution.y[1]
    z_traj = solution.y[2]
    times = solution.t

    fig, axs = plt.subplots(1, 3)
    fig.suptitle("Tungsten dust trajectory in Rarefied Gas")
    axs[0].plot(x_traj * 1e6, y_traj * 1e6, label="Particle Trajectory", color='red')
    axs[0].set_title('x, y coordinates of dust')
    axs[0].set(xlabel='x coord, micron', ylabel='y coord, micron')
    axs[0].grid(True)

    axs[1].plot(x_traj * 1e6, z_traj * 1e6, label="Particle Trajectory", color='blue')
    axs[1].set_title('x, z coordinates of dust')
    axs[1].set(xlabel='x coord, micron', ylabel='z coord, micron')
    axs[1].grid(True)

    axs[2].plot(z_traj * 1e6, y_traj * 1e6,  label="Particle Trajectory", color='blue')
    axs[2].set_title('z, y coordinates of dust')
    axs[2].set(xlabel='z coord, micron', ylabel='y coord, micron')
    axs[2].grid(True)

    plt.show()

    fig, axs = plt.subplots(1, 3)
    fig.suptitle("Tungsten dust trajectory over time in Rarefied Gas")
    axs[0].plot(times, x_traj * 1e6, color='red')
    axs[0].set_title('x coordinate of dust')
    axs[0].set(ylabel='x coord, micron', xlabel='Time, sec')
    axs[0].grid(True)

    axs[1].plot(times, y_traj * 1e6, color='blue')
    axs[1].set_title('y coordinate of dust')
    axs[1].set(ylabel='y coord, micron', xlabel='Time, sec')
    axs[1].grid(True)

    axs[2].plot(times, z_traj * 1e6, color='green')
    axs[2].set_title('z coordinate of dust')
    axs[2].set(ylabel='z coord, micron', xlabel='Time, sec')
    axs[2].grid(True)

    plt.show()
    print('Plotting finished')

def threeDSimpleVisualiser(solution : SimpleNamespace | np.ndarray, mesh) -> None:
    '''
    sol : SimpleNamespace
            An object, that has two pairs: time under key t, and state ([position, velocity]) under key y
            or numpy array, contatining position in the first 3 rows
        mesh : PolyData
            Dataset consisting of the mesh of the 3-d model in which to plot the trajectory 
        '''
    if isinstance(solution,SimpleNamespace):
        traj = solution.y[0:3].T
    else:
        traj = solution[0:3]
    # --- 3D PyVista Plotting ---
    print('Plotting 3D start')
    
    # Create line cells connecting trajectory points
    trajectory_line = pv.lines_from_points(traj)

    plotter = pv.Plotter()

    # Add VTK Mesh Surface with Transparency/Opacity
    plotter.add_mesh(mesh, color='lightblue', opacity=0.3, show_edges=True, label='Geometry Mesh')
    # Add Trajectory Line
    plotter.add_mesh(trajectory_line, color='red', line_width=4, label='Particle Trajectory')
    # Optional: Highlight Start and End Points
    plotter.add_mesh(pv.PolyData([traj[0]]) , color='green', point_size=12, render_points_as_spheres=True, label='Start')
    plotter.add_mesh(pv.PolyData([traj[-1]]), color='yellow', point_size=12, render_points_as_spheres=True, label='End')

    plotter.add_legend()    # type: ignore
    plotter.add_axes()      # type: ignore
    plotter.show_grid()     # type: ignore
    
    # Display interactive 3D window
    plotter.show()
    print('Plotting finished')

def threeDPolyVisualiser(solution : List[SimpleNamespace] | List[np.ndarray], mesh) -> None:
    '''
    sol : SimpleNamespace
            An list of objects, that each has two pairs: time under key t, and state ([position, velocity]) under key y
            or list of numpy arrays, contatining position in the first 3 rows
        mesh : PolyData
            Dataset consisting of the mesh of the 3-d model in which to plot the trajectory 
        '''
    print('Plotting 3D start')
    plotter = pv.Plotter()
    # Add VTK Mesh Surface with Transparency/Opacity
    plotter.add_mesh(mesh, color='lightblue', opacity=0.3, show_edges=True, label='Geometry Mesh')

    i = 0
    for trajectory in solution:
        color = np.random.rand(3,)  # Random color for each trajectory
        if isinstance(trajectory, SimpleNamespace):
            traj = trajectory.y[0:3].T
        else:
            traj = trajectory[0:3]
        # --- 3D PyVista Plotting ---
        # Create line cells connecting trajectory points
        trajectory_line = pv.lines_from_points(traj)          
        # Add Trajectory Line
        plotter.add_mesh(trajectory_line, color=color, line_width=4, label='Particle Trajectory')

        # Optional: Highlight Start and End Points
        plotter.add_mesh(pv.PolyData([traj[0]]) , color='green', point_size=12, render_points_as_spheres=True, label='Start')
        plotter.add_mesh(pv.PolyData([traj[-1]]), color='yellow', point_size=12, render_points_as_spheres=True, label='End')

    plotter.add_legend()    # type: ignore
    plotter.add_axes()      # type: ignore
    plotter.show_grid()     # type: ignore
        
    # Display interactive 3D window
    plotter.show()
    print('Plotting finished')

def savePlot(solution : SimpleNamespace | np.ndarray, mesh, dust_size : float, init, type : str = 'Single', time : str = '0') -> None:
    '''
    Saves the plot of the trajectory and mesh to a VTK file.
    
    Parameters:
    solution : SimpleNamespace | np.ndarray
        An object that has two pairs: time under key t, and state ([position, velocity]) under key y
        or numpy array, containing position in the first 3 rows.   
    '''
    print('Saving plot...')
    if isinstance(solution,SimpleNamespace):
        traj = solution.y[0:3].T
    else:
        traj = solution[0:3]
    # --- 3D PyVista Plotting ---
    # Create line cells connecting trajectory points
    trajectory_line = pv.lines_from_points(traj)
    if type == 'Single':
        trajectory_line.save(f'./python_post_process/results/traj_{dust_size:.0e}m_{time}_{init[0]}_{init[1]}_{init[2]}.vtk')
        mesh.save(f'./python_post_process/results/mesh.vtk')
    elif type == 'poly':
        trajectory_line.save(f'./python_post_process/results/traj_{dust_size:.0e}m_poly_{init[0]}_{init[1]}_{init[2]}.vtk')
        mesh.save(f'./python_post_process/results/mesh.vtk')

def meshPointPlot(mesh, point) -> None:
    '''
    Plots the mesh in 3D.
    
    Parameters:
    mesh : PolyData
        Dataset consisting of the mesh of the 3-d model to plot.
    point : list
        The coordinates of the point to plot.
    '''
    print('Plotting mesh...')
    plotter = pv.Plotter()
    plotter.add_mesh(mesh, color='lightblue', opacity=0.3, show_edges=True, label='Geometry Mesh')
    plotter.add_mesh(pv.PolyData([point]), color='green', point_size=12, render_points_as_spheres=True, label='Start')
    plotter.add_legend()    # type: ignore
    plotter.add_axes()      # type: ignore
    plotter.show_grid()     # type: ignore
    plotter.show()
    print('Mesh plotting finished.')



import numpy as np


def analyze_dust_transport(
    particles,
    density,
    diameter,
    R0 = 8,
    percentile_bins=(0, 50, 80, 95, 100),
    angle_bin_width=30
):
    """
    Analyze dust transport in an axisymmetric tokamak.

    Coordinates:
        x, y: toroidal plane
        z: vertical
        R0: tokamak major radius [m]

    Inputs:
        particles: list of SimpleNamespace objects
        density: particle material density [kg/m^3]
        diameter: spherical particle diameter [m]
        R0: tokamak major radius [m]

    Returns:
        Dictionary containing displacement, transport,
        angular statistics, angular distributions,
        and percentile transport distributions.
    """

    if len(particles) == 0:
        raise ValueError("Particle list is empty.")

    if density <= 0 or diameter <= 0 or R0 <= 0:
        raise ValueError("Density, diameter and R0 must be positive.")

    if not 0 < angle_bin_width <= 360:
        raise ValueError("angle_bin_width must be in (0, 360].")

    if (
        len(percentile_bins) < 2
        or percentile_bins[0] != 0
        or percentile_bins[-1] != 100
        or np.any(np.diff(percentile_bins) <= 0)
    ):
        raise ValueError("Percentile bins must increase from 0 to 100.")

    # Particle mass
    radius = diameter / 2
    mass = density * (4 / 3) * np.pi * radius**3

    # Storage
    initial_positions = []
    final_positions = []

    net_displacements = []
    maximum_excursions = []

    toroidal_angles = []
    poloidal_angles = []

    toroidal_path = []
    poloidal_path = []

    initial_times = []
    final_times = []

    # --------------------------------------------------
    # Process particles
    # --------------------------------------------------

    for particle in particles:

        data = np.asarray(particle.y.T, dtype=float)
        t = np.asarray(particle.t, dtype=float)

        if data.ndim != 2 or data.shape[1] != 6:
            raise ValueError("particle.y must have shape (N, 6).")

        if len(data) != len(t) or len(t) < 2:
            raise ValueError("Invalid particle trajectory or time array.")

        if not np.all(np.isfinite(data)) or not np.all(np.isfinite(t)):
            raise ValueError("NaN or infinite particle data.")

        if np.any(np.diff(t) <= 0):
            raise ValueError("Time must be strictly increasing.")

        pos = data[:, :3]

        x, y, z = pos.T

        # Cylindrical and poloidal coordinates
        rho = np.sqrt(x**2 + y**2)

        minor_r = np.sqrt((rho - R0)**2 + z**2)

        phi = np.unwrap(np.arctan2(y, x))

        theta = np.unwrap(
            np.arctan2(z, rho - R0)
        )

        # Angular displacement relative to initial position
        dphi = phi - phi[0]
        dtheta = theta - theta[0]

        # Cartesian displacement
        r0 = pos[0]
        rf = pos[-1]

        displacement = np.linalg.norm(pos - r0, axis=1)

        net = displacement[-1]
        max_excursion = np.max(displacement)

        # Toroidal and poloidal angular transport
        delta_phi = np.diff(phi)
        delta_theta = np.diff(theta)

        # Arc-length integration
        toroidal_distance = np.sum(
            0.5 * (rho[:-1] + rho[1:]) *
            np.abs(delta_phi)
        )

        poloidal_distance = np.sum(
            0.5 * (minor_r[:-1] + minor_r[1:]) *
            np.abs(delta_theta)
        )

        # Save results
        initial_positions.append(r0)
        final_positions.append(rf)

        net_displacements.append(net)
        maximum_excursions.append(max_excursion)

        toroidal_angles.append(dphi[-1])
        poloidal_angles.append(dtheta[-1])

        toroidal_path.append(toroidal_distance)
        poloidal_path.append(poloidal_distance)

        initial_times.append(t[0])
        final_times.append(t[-1])

    # --------------------------------------------------
    # Convert to arrays
    # --------------------------------------------------

    initial_positions = np.asarray(initial_positions)
    final_positions = np.asarray(final_positions)

    net_displacements = np.asarray(net_displacements)
    maximum_excursions = np.asarray(maximum_excursions)

    toroidal_angles = np.asarray(toroidal_angles)
    poloidal_angles = np.asarray(poloidal_angles)

    toroidal_path = np.asarray(toroidal_path)
    poloidal_path = np.asarray(poloidal_path)

    n = len(particles)
    total_mass = n * mass

    if not np.allclose(initial_times, initial_times[0]):
        raise ValueError("Different initial times.")

    if not np.allclose(final_times, final_times[0]):
        raise ValueError("Different final times.")

    # --------------------------------------------------
    # General transport parameters
    # --------------------------------------------------

    transport = mass * np.sum(net_displacements)

    max_transport = np.max(maximum_excursions)

    center_of_mass = np.mean(final_positions, axis=0)

    spatial_dispersion = np.sqrt(
        np.mean(
            np.sum((final_positions - center_of_mass)**2, axis=1)
        )
    )

    center_of_mass_displacement = np.linalg.norm(
        center_of_mass - np.mean(initial_positions, axis=0)
    )

    # --------------------------------------------------
    # Angular statistics
    # --------------------------------------------------

    def angular_statistics(angles):
        """
        Angles are cumulative signed angular displacements.
        Results are expressed in degrees.
        """

        deg = np.rad2deg(angles)

        return {
            "minimum": np.min(deg),
            "maximum": np.max(deg),
            "mean": np.mean(deg),
            "median": np.median(deg),
            "mean_absolute": np.mean(np.abs(deg)),
            "maximum_absolute": np.max(np.abs(deg)),
            "std": np.std(deg),
            "percentiles": {
                str(p): np.percentile(deg, p)
                for p in [5, 25, 50, 75, 80, 90, 95, 99]
            }
        }

    # --------------------------------------------------
    # Angular histogram
    # --------------------------------------------------

    def angular_distribution(angles):
        """
        Distribution of signed final angular displacement.
        Wrapped to [-180, 180) degrees.
        """

        deg = (np.rad2deg(angles) + 180) % 360 - 180

        edges = np.arange(
            -180,
            180 + angle_bin_width,
            angle_bin_width
        )

        if edges[-1] < 180:
            edges = np.append(edges, 180)

        counts, edges = np.histogram(deg, bins=edges)

        percentages = counts / n * 100

        return {
            "edges_deg": edges,
            "counts": counts,
            "percentages": percentages
        }

    # --------------------------------------------------
    # Percentile transport distribution
    # --------------------------------------------------

    def percentile_distribution(distances):
        """
        Groups particles according to their transport
        distance percentile.

        Example:
            0-50%
            50-80%
            80-95%
            95-100%
        """

        quantiles = np.percentile(distances, percentile_bins)

        groups = []

        for i in range(len(percentile_bins) - 1):

            low = quantiles[i]
            high = quantiles[i + 1]

            # Half-open intervals, except the last interval
            if i == len(percentile_bins) - 2:
                mask = (distances >= low) & (distances <= high)
            else:
                mask = (distances >= low) & (distances < high)

            count = np.sum(mask)

            groups.append({
                "percentile_range": (
                    percentile_bins[i],
                    percentile_bins[i + 1]
                ),
                "distance_range_m": (low, high),
                "particle_count": int(count),
                "particle_percentage": count / n * 100,
                "mass_percentage": count / n * 100,
                "mean_distance_m": (
                    np.mean(distances[mask]) if count else 0
                )
            })

        return groups

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    return {

        "particle_count": n,
        "particle_mass": mass,
        "total_mass": total_mass,

        "net_displacement": net_displacements,
        "mean_net_displacement": np.mean(net_displacements),

        "maximum_excursion": maximum_excursions,
        "mean_maximum_excursion": np.mean(maximum_excursions),

        "transport": transport,
        "mean_transport_distance": np.mean(net_displacements),

        "maximum_transport_distance": max_transport,

        "center_of_mass": center_of_mass,
        "center_of_mass_displacement": center_of_mass_displacement,
        "mass_spatial_dispersion": spatial_dispersion,

        "toroidal": {
            "net_angle_deg": np.rad2deg(toroidal_angles),
            "angular_statistics": angular_statistics(toroidal_angles),
            "angular_distribution": angular_distribution(toroidal_angles),
            "transport_distance_m": toroidal_path,
            "mean_transport_distance_m": np.mean(toroidal_path),
            "maximum_transport_distance_m": np.max(toroidal_path),
            "percentile_distribution": percentile_distribution(toroidal_path)
        },

        "poloidal": {
            "net_angle_deg": np.rad2deg(poloidal_angles),
            "angular_statistics": angular_statistics(poloidal_angles),
            "angular_distribution": angular_distribution(poloidal_angles),
            "transport_distance_m": poloidal_path,
            "mean_transport_distance_m": np.mean(poloidal_path),
            "maximum_transport_distance_m": np.max(poloidal_path),
            "percentile_distribution": percentile_distribution(poloidal_path)
        },

        "initial_time": initial_times[0],
        "final_time": final_times[0]
    }

