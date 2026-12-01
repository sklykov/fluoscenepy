# -*- coding: utf-8 -*-
"""
Main script for the 'fluoscenepy' package.

@author: Sergei Klykov, '@sklykov' on GitHub

@license: MIT, @year: 2026

"""
# %% Imports, module variables
import logging
import random
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse
from numpy.typing import DTypeLike

from .utils.comp_funcs import (
    delete_coordinates_from_list,
    get_ellipse_sizes,
    get_radius_gaussian,
    get_random_central_shifts,
    get_random_max_intensity,
    get_random_shape_props,
    print_out_elapsed_t,
    set_binary_mask_coords_in_loop,
)

# Local imports from a local folders - unified relative imports - this script is used in a library (package) context
from .utils.raw_objects_gen import continuous_shaped_bead, discrete_shaped_bead, discrete_shaped_ellipse

# Flag for using numba for compilation of computation methods
numba_installed = False
try:
    import numba
    if numba is not None:
        numba_installed = True
        logging.getLogger('numba').setLevel(logging.WARNING)  # disable many DEBUG level logs caused by numba during compilation
except ModuleNotFoundError:
    pass

if numba_installed:
    from .utils.acc_comp_funcs import generate_coordinates_list, set_binary_mask_coordinates
    from .utils.compiled_objects_gen import discrete_shaped_bead_acc, discrete_shaped_ellipse_acc


_ImageType = str | type[np.uint8] | type[np.uint16] | type[np.float64]


# %% Scene (image) class def.
class UscopeScene:
    """
    Replicate the common fluorescence microscopic image (frame or 'scene').

    \nThis class simulates the bright objects with round and elongate shapes as the basic examples of imaged objects. \n
    The ratio behind development of this class - to get the ground truth images for image processing workflows tests. \n
    For more complex and useful cases, please, check the References.

    References
    ----------
    In general, there is no references for implementation. For the used noise models, see the 'add_noise method'.

    """

    # Class parameters
    width: int = 4; height: int = 4; __warn_message: str = ""; max_pixel_value: int | float | np.integer | np.floating = 255
    img_type: DTypeLike = np.uint8
    acceptable_img_types: tuple[_ImageType, ...] = ('uint8', 'uint16', 'float', np.uint8, np.uint16, np.float64)
    shape: tuple[int, int] = (height, width); shape_types: tuple[str, ...] = ('mixed', 'round', 'r', 'ellipse', 'el')
    image: np.ndarray | None = None  # now, image can be None as well as np.ndarray after generation
    __image_cleared: bool = True  # for tracking that the scene was cleared (zeroed)
    __available_coordinates: list = []; __binary_placement_mask: np.ndarray | None = None
    denoised_image: np.ndarray | None = None  # keep copy of an initial, free from noise image
    __restricted_coordinates: list = []; __noise_added: bool = False  # for tracking that the noise has been added
    # short identifiers for the supported casting options as strings
    __cast_options: tuple[str, ...] = ("neg.norm.", "int8", "int16", "norm", "uint8", "uint16", "0,1", "min-max", "z-score")
    __noise_props: tuple[int | None, int | float | None, int | float | None, float] | None = None

    def __init__(self, width: int, height: int, image_type: _ImageType = 'uint8',
                 numba_precompile: bool = True):
        """
        Initialize a blank microscopy scene.

        Parameters
        ----------
        width : int
            Width of the scene in pixels, at least 4.
        height : int
            Height of the scene in pixels, at least 4.
        image_type : str or NumPy scalar type, optional
            One of 'uint8', 'uint16', 'float', np.uint8, np.uint16 or np.float64. The default is 'uint8'.
        numba_precompile : bool, optional
            Compile the shape-calculation functions in advance if Numba is installed. The default is True.

        Raises
        ------
        ValueError
            If either dimension is less than 4 pixels or the image type is unsupported.

        """
        # Check provided width and height
        if width < 4 or height < 4:
            raise ValueError(f"Provided dimensions ({width}x{height}) is less than 4")
        if width > 10000 or height > 10000:
            __warn_message = f"Provided dimensions ({width}x{height}) pixels are unrealistic for the common image"
            warnings.warn(__warn_message, stacklevel=2)  # stacklevel=2 corresponds to a caller method, not this library line
        self.width = width; self.height = height
        # Check an image type
        if image_type not in self.acceptable_img_types:
            raise ValueError(f"Provided image type '{image_type}' not in the acceptable list of types: " + str(self.acceptable_img_types))
        else:
            if image_type == 'uint8' or image_type == np.uint8:
                self.max_pixel_value = np.iinfo(np.uint8).max; self.img_type = np.uint8
            elif image_type == 'uint16' or image_type == np.uint16:
                self.max_pixel_value = np.iinfo(np.uint16).max; self.img_type = np.uint16
            elif image_type == 'float' or image_type == np.float64:
                self.max_pixel_value = 1.0; self.img_type = np.float64
        # Initialize zero scene
        self.image = np.zeros(shape=(height, width), dtype=self.img_type)
        self.__image_cleared = True; self.shape = (self.height, self.width)
        self.methods_precompiled = False  # flag for retaining if the objects shape calculation methods precompiled
        self.fluo_objects: list[FluorObj] = []  # initially, no objects are stored
        # Precompile of calculation methods for making calculations more convenient
        if numba_precompile and numba_installed:
            self.precompile_methods()

    # %% Objects specification / generation
    @classmethod
    def get_random_objects(cls, mean_size: int | float | tuple[int | float, int | float],
                           size_std: int | float | tuple[int | float, int | float],
                           intensity_range: tuple[int | float, int | float],
                           n_objects: int = 2, shapes: str = 'round', image_type: _ImageType = 'uint8',
                           verbose_info: bool = False, accelerated: bool = False) -> tuple["FluorObj", ...]:
        """
        Generate objects with randomized shape sizes, for shape types: 'round', 'ellipse', 'mixed' (random choice between first two).

        Objects should be instances of FluorObj() class from this module.

        Parameters
        ----------
        mean_size : int, float or tuple \n
            Mean size(-s) of randomized objects. Integer or float is supposed to be used for round particles, tuple - for ellipse. \n
        size_std : int, float or tuple \n
            Standard deviation of mean size(-s). \n
        intensity_range : tuple \n
            (Min, Max) intensities for randomized choice of the maximum intensity along the profile. \n
        n_objects : int, optional \n
            Number of generated objects. The default is 2. \n
        shapes : str, optional \n
            Implemented in FluorObj() shapes: 'round', 'ellipse' or 'mixed' them (randomly selected). The default is 'round'. \n
        image_type : str or NumPy scalar type, optional \n
            Image type of the scene on which the objects will be placed and cast to. The default is 'uint8'. \n
        verbose_info : bool, optional \n
            Flag for printing out verbose information about the generation progress (use it for many objects generation).
            The default is False. \n
        accelerated : bool, optional \n
            Flag for attempting acceleration of objects shape calculation by using 'numba' library compilation. \n

        Raises
        ------
        ValueError  \n
            See the provided description in the exception traceback. \n

        Returns
        -------
        tuple \n
            Packed instances of FluorObj() class with the generated objects.

        """
        if verbose_info:
            t_ov_1 = time.perf_counter()
        # Check input parameters for consistency
        if shapes not in cls.shape_types:
            raise ValueError(f"Please provide the supported shape type for generation from a list: {cls.shape_types}")
        max_intensity = max(intensity_range); raise_exception = False  # define max provided intensity
        if image_type in ('uint8', np.uint8) and max_intensity > np.iinfo(np.uint8).max:
            raise_exception = True
        if image_type in ('uint16', np.uint16) and max_intensity > np.iinfo(np.uint16).max:
            raise_exception = True
        if raise_exception:
            raise ValueError(f"Max intensity from the range {intensity_range} is incompatible with the provided image type {image_type}")
        fl_objects = []  # for storing generated objects
        r = None; r_std = None  # default parameters for round objects
        # Printout warning if the method called with parameters leading to the long calculations
        if verbose_info and not accelerated and np.min(mean_size) >= 4.0 and n_objects >= 10:
            print(f"***** Note that the overall generation will take more than ~ {round(1.075*n_objects, 1)} sec. *****", flush=True)
        if verbose_info and accelerated and np.min(mean_size) >= 4.0 and n_objects >= 34:
            print(f"***** Note that the overall generation will take more than ~ {round(0.3*n_objects, 1)} sec. *****", flush=True)
        # Generation loop
        for i in range(n_objects):
            if verbose_info:
                t1 = time.perf_counter()
                print(f"Started generation of #{i+1} object", flush=True)
            if shapes == 'mixed':
                shape_type, r, r_std = get_random_shape_props(mean_size, size_std)
            else:
                shape_type = shapes
                if (shape_type == 'round' or shape_type == 'r') and (isinstance(mean_size, tuple) or isinstance(size_std, tuple)):
                    _, r, r_std = get_random_shape_props(mean_size, size_std)
            # Random selection of object parameters: shifts, max intensity
            i_shift, j_shift = get_random_central_shifts(); fl_intensity = get_random_max_intensity(intensity_range)
            # Round shaped object generation
            if (shape_type == 'round' or shape_type == 'r') and isinstance(r, (int, float)) and isinstance(r_std, (int, float)):
                radius = get_radius_gaussian(r=None, r_std=None, mean_size=r, size_std=r_std)  # Gaussian-distributed random value
                # Generating the object and calculating its shape, cast and crop it
                fl_object = FluorObj(typical_size=2.0*radius, center_shifts=(i_shift, j_shift)); fl_object.get_shape(accelerated=accelerated)
                fl_object.crop_shape(); fl_object.get_casted_shape(max_pixel_value=fl_intensity, image_type=image_type)
                fl_objects.append(fl_object)
            # Ellipse shaped object generation
            elif (shape_type == 'ellipse' or shape_type == 'el') and isinstance(mean_size, tuple) and isinstance(size_std, tuple):
                ellipse_sizes = get_ellipse_sizes(mean_size, size_std)
                fl_object = FluorObj(typical_size=ellipse_sizes, center_shifts=(i_shift, j_shift), shape_type='ellipse')
                fl_object.get_shape(accelerated=accelerated); fl_object.crop_shape()  # calculate normalized shape and crop it
                fl_object.get_casted_shape(max_pixel_value=fl_intensity, image_type=image_type); fl_objects.append(fl_object)
            else:
                raise ValueError("\nSome of input variables combination is not valid:", shape_type, mean_size, size_std)
            if verbose_info:
                print_out_elapsed_t(t1, operation=f"Generation of obj. #{i+1} out of {n_objects}")
        if verbose_info:
            print_out_elapsed_t(t_ov_1, operation="Overall generation")
        return tuple(fl_objects)

    def get_objects_acc(self, mean_size: int | float | tuple[int | float, int | float],
                        size_std: int | float | tuple[int | float, int | float], intensity_range: tuple[int | float, int | float],
                        n_objects: int = 2, shapes: str = 'round', image_type: _ImageType = 'uint8',
                        verbose_info: bool = False) -> tuple["FluorObj", ...]:
        """
        Generate objects with randomized shape sizes, for shape types: 'round', 'ellipse', 'mixed' (random choice between first two).

        This method is accelerated by utilizing the 'numba' library compilation of called inside methods. \n
        Objects should be instances of FluorObj() class from this module.

        Parameters
        ----------
        mean_size : int, float or tuple \n
            Mean size(-s) of randomized objects. Integer or float is supposed to be used for round particles, tuple - for ellipse. \n
        size_std : int, float or tuple \n
            Standard deviation of mean size(-s). \n
        intensity_range : tuple  \n
            (Min, Max) intensities for randomized choice of the maximum intensity along the profile.  \n
        n_objects : int, optional  \n
            Number of generated objects. The default is 2.  \n
        shapes : str, optional  \n
            Implemented in FluorObj() shapes: 'round', 'ellipse' or 'mixed' them (randomly selected). The default is 'round'.   \n
        image_type : str or NumPy scalar type, optional \n
            Image type of the scene on which the objects will be placed and cast to. The default is 'uint8'.  \n
        verbose_info : bool, optional  \n
            Flag for printing out verbose information about the generation progress (use it for many objects generation).
            The default is False. \n

        Raises
        ------
        ValueError \n
            See the provided description in the exception traceback. \n

        Returns
        -------
        tuple \n
            Packed instances of FluorObj() class with the generated objects.

        """
        if verbose_info:
            t_ov_1 = time.perf_counter()
        # Checking input values for consistency
        if shapes not in self.shape_types:
            raise ValueError(f"Please provide the supported shape type for generation from a list: {self.shape_types}")
        if not numba_installed:
            raise ValueError("Method can be called if only 'numba' package is installed")
        max_intensity = max(intensity_range); raise_exception = False  # define max provided intensity
        if image_type in ('uint8', np.uint8) and max_intensity > np.iinfo(np.uint8).max:
            raise_exception = True
        if image_type in ('uint16', np.uint16) and max_intensity > np.iinfo(np.uint16).max:
            raise_exception = True
        if raise_exception:
            raise ValueError(f"Max intensity from the range {intensity_range} is incompatible with the provided image type {image_type}")
        # Generation parameters
        fl_objects = []  # for storing generated objects
        r = None; r_std = None  # default parameters for round objects
        # Generation loop
        for i in range(n_objects):
            if verbose_info:
                t1 = time.perf_counter()
                print(f"Started generation of #{i+1} object", flush=True)
            if shapes == 'mixed':
                shape_type, r, r_std = get_random_shape_props(mean_size, size_std)
            else:
                shape_type = shapes
                if (shape_type == 'round' or shape_type == 'r') and (isinstance(mean_size, tuple) or isinstance(size_std, tuple)):
                    _, r, r_std = get_random_shape_props(mean_size, size_std)
            # Random selection of object parameters: shifts, max intensity
            i_shift, j_shift = get_random_central_shifts(); fl_intensity = get_random_max_intensity(intensity_range)
            # Round shaped object generation
            if (shape_type == 'round' or shape_type == 'r') and isinstance(r, (int, float)) and isinstance(r_std, (int, float)):
                radius = get_radius_gaussian(r=None, r_std=None, mean_size=r, size_std=r_std)  # Gaussian-distributed random value
                # Generating the object and calculating its shape, cast and crop it
                fl_object = FluorObj(typical_size=2.0*radius, center_shifts=(i_shift, j_shift)); fl_object.get_shape(accelerated=True)
                fl_object.crop_shape(); fl_object.get_casted_shape(max_pixel_value=fl_intensity, image_type=image_type)
                fl_objects.append(fl_object)
            # Ellipse shaped object generation
            elif (shape_type == 'ellipse' or shape_type == 'el') and isinstance(mean_size, tuple) and isinstance(size_std, tuple):
                ellipse_sizes = get_ellipse_sizes(mean_size, size_std)
                fl_object = FluorObj(typical_size=ellipse_sizes, center_shifts=(i_shift, j_shift), shape_type='ellipse')
                fl_object.get_shape(accelerated=True); fl_object.crop_shape()  # calculate normalized shape and crop it
                fl_object.get_casted_shape(max_pixel_value=fl_intensity, image_type=image_type); fl_objects.append(fl_object)
            else:
                 raise ValueError("\nSome of input variables combination is not valid:", shape_type, mean_size, size_std)
            if verbose_info:
                print_out_elapsed_t(t1, operation=f"Generation of obj. #{i+1} out of {n_objects}")
        if verbose_info:
            print_out_elapsed_t(t_ov_1, operation="Overall generation")
        return tuple(fl_objects)

    def precompile_methods(self, verbose_info: bool = False) -> bool:
        """
        Precompile computation methods in 'get_random_objects' chain of methods calls.

        Parameters
        ----------
        verbose_info : bool, optional  \n
            Flag for more prints out about calculations timing and status. The default is False. \n

        Returns
        -------
        bool  \n
            - True, if methods have been precompiled (prerequisite - 'numba' library installed).

        """
        if not self.methods_precompiled:
            if verbose_info:
                t_ov_1 = time.perf_counter()
            # Compile both shape paths using temporary objects
            round_obj = FluorObj(typical_size=2.02, center_shifts=(0.1, -0.2))
            ellipse_obj = FluorObj(typical_size=(2.02, 1.52, np.pi / 3.0), center_shifts=(-0.1, 0.2), shape_type='ellipse')
            round_obj.get_shape(accelerated=True)
            ellipse_obj.get_shape(accelerated=True)
            self.methods_precompiled = True
            if verbose_info:
                print_out_elapsed_t(t_ov_1, "*** Precompilation")
        return self.methods_precompiled

    @staticmethod
    def get_round_objects(mean_size: float, size_std: float, intensity_range: tuple[int | float, int | float], n_objects: int = 2,
                          shape_r_type: str = 'mixed', image_type: _ImageType = 'uint8') -> tuple["FluorObj", ...]:
        """
        Generate round shaped objects (as FluorObj class instances) with continuous shapes (see FluorObj class documentation).

        Parameters
        ----------
        mean_size : float  \n
            Mean size of objects in pixels.  \n
        size_std : float  \n
            Standard deviation of objects sizes. \n
        intensity_range : tuple \n
            Intensity range for selection of maximum object intensity. \n
        n_objects : int, optional \n
            Number of generated objects. The default is 2. \n
        shape_r_type : str, optional \n
            Acceptable by FluorObj class round and computed shape types. The default is 'mixed'. \n
        image_type : str or NumPy scalar type, optional \n
            Type of image used for a scene. The default is 'uint8'. \n

        Returns
        -------
        tuple  \n
            Generated objects.

        """
        fl_objects = []; min_intensity, max_intensity = intensity_range; fl_intensity: int | float
        shape_types = FluorObj.valuable_round_shapes[:]; random.shuffle(shape_types)
        for _ in range(n_objects):
            # Random selection of central shifts for placement
            i_shift = round(random.random(), 3); j_shift = round(random.random(), 3)  # random generation of central pixel shifts
            # Checking that shifts are generated in the subpixel range and correcting it if not
            if i_shift >= 1.0:
                i_shift -= round(random.random(), 3)*0.25
            if j_shift >= 1.0:
                j_shift -= round(random.random(), 3)*0.25
            radius = abs(random.gauss(mu=mean_size, sigma=size_std))  # get the abs. value of radius from Gaussian distribution
            # Random selection of max intensity for the profile casting
            if isinstance(min_intensity, int) and isinstance(max_intensity, int):
                fl_intensity = random.randrange(min_intensity, max_intensity, 1)
            elif isinstance(min_intensity, float) and isinstance(max_intensity, float):
                fl_intensity = random.uniform(a=min_intensity, b=max_intensity)
            # Checking generated radius for consistency
            if radius < 0.5:
                radius += random.uniform(a=1.0-radius, b=1.0)
            # If mixed type, selecting randomly the shape type
            if shape_r_type == 'mixed':
                shape_sel_type = random.choice(shape_types)
            else:
                shape_sel_type = shape_r_type
            # Generating the round shaped object with continuous function used for shape calculation
            fl_object = FluorObj(typical_size=2.0*radius, center_shifts=(i_shift, j_shift), border_type='co', shape_method=shape_sel_type)
            fl_object.get_shape(); fl_object.crop_shape()  # calculate normalized shape and crop it
            fl_object.get_casted_shape(max_pixel_value=fl_intensity, image_type=image_type); fl_objects.append(fl_object)
        return tuple(fl_objects)

    # %% Randomly assigning coordinates for objects
    def set_random_places(self, fluo_objects: tuple["FluorObj", ...] = (), overlapping: bool = True, touching: bool = True,
                          only_within_scene: bool = False, verbose_info: bool = False) -> tuple["FluorObj", ...]:
        """
        Set random coordinates within scene (or partially outside) for provided objects.

        Parameters
        ----------
        fluo_objects : tuple, optional \n
            Tuple with generated instances of FluorObj() class. The default is (). \n
        overlapping : bool, optional \n
            If True, the coordinates will be randomly selected from available ones. \n
            If False, the largest object will be placed firstly, and others will be placed after with checking that the object to be placed
            are not intersected with the already placed objects on previous iterations.  \n
            The default is True. \n
        touching : bool, optional \n
            Flag for allowing objects to touch by their border pixels. Note that if overlapping is True, this flag ignored.
            The default is True. \n
        only_within_scene : bool, optional
            If True, the objects will be placed completely within (inside) the scene. \n
            If False, objects may lay partially outside the scene. The default is False. \n
        verbose_info : bool, optional \n
            Printing out verbose information about performance of placement. The default is False. \n

        Returns
        -------
        tuple \n
            Containing placed objects (FluorObj instances).

        """
        if len(fluo_objects) > 0 and self.image is not None:
            fluo_objects_l = list(fluo_objects)
            # For making verbose information printouts, check the time performance of placement logic
            if verbose_info:
                t1 = time.perf_counter()
            h, w = self.image.shape  # height and width of the image for setting the range of coordinates random selection
            if not overlapping:
                filtered_fluo_obj = []  # storing the objects in the list for excluding the not placed objects if they are not overlapped
                additional_border = 0
                if not touching:
                    additional_border = 1  # additional 1 pixel for excluding the pixels close to the object borders
            # If only_within_scene, sort out the objects based on their sizes and place first the largest one, if not - the smallest one
            if only_within_scene:
                fluo_objects_l.sort(reverse=True)
            elif not overlapping and not only_within_scene:
                fluo_objects_l.sort()
            # Printing out the warning messages (obtained for some useful cases and flags)
            if len(fluo_objects_l) > 1 and verbose_info and fluo_objects_l[0].profile is not None:
                h_fl_obj, w_fl_obj = fluo_objects_l[0].profile.shape  # get the largest object sizes
                if len(fluo_objects_l) >= 5 or (h_fl_obj > 10 and w_fl_obj > 10):
                    if not numba_installed:
                        print("NOTE: Placing algorithm can take quite a long time (depending on the size of objects and scene). \n"
                              + "For acceleration of it install library 'numba' with the recommended version >= 0.57.1", flush=True)
                    print(f"***** Placing of {len(fluo_objects_l)} objects started *****", flush=True)
            if verbose_info and not overlapping:
                if not numba_installed:
                    if h*w > 35000:
                        print("Note that placing algorithm can take long time, starting from several dozens of seconds", flush=True)
                else:
                    if h*w > 110000:
                        print("Note that placing algorithm can take long time, starting from several dozens of seconds", flush=True)
            # Placing loop for provided objects (set random placing coordinates of the upper left pixel for the objects)
            placed_objects = 0  # for printing out the number of placed objects
            for fluo_obj in fluo_objects_l:
                if fluo_obj.profile is not None:
                    if verbose_info:
                        t_obj = time.perf_counter(); print(f"Started placing of #{placed_objects+1} object", flush=True)
                    h_fl_obj, w_fl_obj = fluo_obj.profile.shape  # get object sizes
                    fluo_obj.set_image_sizes(self.image.shape)  # force to account for the used scene shape
                    # Placement logic, if overlapping is allowed - just random spreading objects on the scene
                    if overlapping or (not overlapping and self.__binary_placement_mask is None):
                        # Depending on the flag, defining smallest and largest coordinates (outside the scene borders or only inside)
                        if only_within_scene:
                            i_smallest = 1; j_smallest = 1; i_largest = h-h_fl_obj-1; j_largest = w-w_fl_obj-1
                        else:
                            # smallest placing coordinate = half of object sizes - 1 pixel, analogous for largest coordinates
                            i_smallest = -(h_fl_obj // 2) + 1; j_smallest = -(w_fl_obj // 2) + 1
                            i_largest = (h - h_fl_obj // 2) - 2; j_largest = (w - w_fl_obj // 2) - 2
                        # Random selection of i, j coordinates below
                        i_obj = random.randrange(i_smallest, i_largest, 1); j_obj = random.randrange(j_smallest, j_largest, 1)
                        # Not overlapping, below - place the largest object and create the mask for preventing the overlapping
                        if not overlapping:
                            # Generate the meshgrid of all available for placing coordinates (depending on the placement flag)
                            if not only_within_scene and len(fluo_objects_l) > 1:
                                if not numba_installed:
                                    self.__available_coordinates = [(i_a, j_a) for i_a in range(i_smallest, i_largest)
                                                                    for j_a in range(j_smallest, j_largest)]
                                else:
                                    generate_coordinates_list(1, 3, 1, 3)  # precompile method for acceleration further calls
                                    self.__available_coordinates = generate_coordinates_list(i_smallest, i_largest, j_smallest, j_largest)
                            else:
                                # Below - keep the possible placement close to bottom and right edges of the scene and remove them later
                                if not numba_installed:
                                    self.__available_coordinates = [(i_a, j_a) for i_a in range(i_smallest, h-2)
                                                                    for j_a in range(j_smallest, w-2)]
                                    self.__restricted_coordinates = [(i_a, j_a) for i_a in range(i_smallest, i_largest)
                                                                     for j_a in range(j_smallest, j_largest)]
                                else:
                                    generate_coordinates_list(1, 3, 1, 3)  # precompile method for acceleration further calls
                                    self.__available_coordinates = generate_coordinates_list(i_smallest, h-2, j_smallest, w-2)
                                    self.__restricted_coordinates = generate_coordinates_list(i_smallest, i_largest, j_smallest, j_largest)
                            # Generate the binary mask (instead of the real image or scene) for placing more than 1 object
                            if len(fluo_objects_l) > 1:
                                self.__binary_placement_mask = np.zeros(shape=self.image.shape, dtype='uint8')
                                if not numba_installed:
                                    self.__binary_placement_mask = set_binary_mask_coords_in_loop(self.__binary_placement_mask,
                                                                                                  i_obj-additional_border,
                                                                                                  i_obj+h_fl_obj+additional_border,
                                                                                                  self.image.shape[0],
                                                                                                  j_obj-additional_border,
                                                                                                  j_obj+w_fl_obj+additional_border,
                                                                                                  self.image.shape[1])
                                else:
                                    set_binary_mask_coordinates(np.zeros((2, 2)), 0, 1, 2, 0, 1, 2)  # precompilation
                                    self.__binary_placement_mask = set_binary_mask_coordinates(self.__binary_placement_mask,
                                                                                               i_obj-additional_border,
                                                                                               i_obj+h_fl_obj+additional_border,
                                                                                               self.image.shape[0],
                                                                                               j_obj-additional_border,
                                                                                               j_obj+w_fl_obj+additional_border,
                                                                                               self.image.shape[1])
                                # Exclude the coordinates occupied by the placed object from the available choices for further placements
                                if not numba_installed:
                                    coordinates_for_del = [(i_exc, j_exc)
                                                           for i_exc in range(i_obj-additional_border, i_obj+h_fl_obj+additional_border)
                                                           for j_exc in range(j_obj-additional_border, j_obj+w_fl_obj+additional_border)]
                                else:
                                    coordinates_for_del = generate_coordinates_list(i_obj-additional_border, i_obj+h_fl_obj+additional_border,
                                                                                    j_obj-additional_border, j_obj+w_fl_obj+additional_border)
                                self.__available_coordinates = delete_coordinates_from_list(coordinates_for_del,
                                                                                            self.__available_coordinates)
                            filtered_fluo_obj.append(fluo_obj)  # storing the 1st placed and not overlapped objects
                            random.shuffle(self.__available_coordinates)  # shuffle available coordinates
                        fluo_obj.set_coordinates((i_obj, j_obj)); placed_objects += 1  # set random place of the object within the image
                        if verbose_info:
                            print("# of placed objects:", placed_objects, "out of", len(fluo_objects_l), flush=True)
                            print_out_elapsed_t(t_obj, operation="Placing 1st object")
                    else:
                        # Trying to place the object in the randomly selected from remaining coordinates place and checking if there is no
                        # intersections with already placed objects, regulate # of attempts to place below in the while condition
                        if verbose_info:
                            t_obj = time.perf_counter()
                        i_attempts = 0; placed = False; available_correcting_coordinates = self.__available_coordinates[:]
                        # Adapting max number of attempts
                        if 0 < len(available_correcting_coordinates) < 50:
                            max_attempts = len(available_correcting_coordinates)
                        else:
                            max_attempts = 50  # limiting max number of attempts to find suitable coordinates
                        # Trying to place the object and check for intersections with the other ones
                        border_coordinates_deleted = False
                        while (not placed and i_attempts < max_attempts) and len(available_correcting_coordinates) > 0:
                            overlapped = False  # flag for checking if the object is overlapped with the occupied place on a binary mask
                            # randomly choose from the available coordinates
                            if not only_within_scene:
                                i_obj, j_obj = random.choice(available_correcting_coordinates)
                            else:
                                if not border_coordinates_deleted:
                                    i_obj, j_obj = random.choice(self.__restricted_coordinates)
                                else:
                                    i_obj, j_obj = random.choice(available_correcting_coordinates)
                            # Vectorized form of the overlapping check
                            i_max, j_max = self.__binary_placement_mask.shape; i_max -= 1; j_max -= 1
                            # Define the region of the placement mask for checking
                            if i_obj-additional_border < 0:
                                i_start = 0
                            else:
                                i_start = i_obj - additional_border
                            if j_obj-additional_border < 0:
                                j_start = 0
                            else:
                                j_start = j_obj - additional_border
                            if i_obj + h_fl_obj + additional_border > i_max:
                                i_finish = i_max
                            else:
                                i_finish = i_obj + h_fl_obj + additional_border
                            if j_obj + w_fl_obj + additional_border > j_max:
                                j_finish = j_max
                            else:
                                j_finish = j_obj + w_fl_obj + additional_border
                            if np.max(self.__binary_placement_mask[i_start:i_finish, j_start:j_finish]) > 0:
                                overlapped = True; placed = False; i_attempts += 1
                                try:
                                    available_correcting_coordinates.remove((i_obj, j_obj))
                                    self.__available_coordinates.remove((i_obj, j_obj))
                                except ValueError:
                                    pass
                            # Check that object placed and if not, delete border pixels for placing (long-lasting function)
                            if not overlapped:
                                placed = True; break
                            else:
                                # Prevent placing out of scene by removing from available coordinates
                                if only_within_scene:
                                    if not numba_installed:
                                        coordinates_for_del = [(i_exc, j_exc) for i_exc in range(h-h_fl_obj, h-2) for j_exc in range(1, w-2)]
                                        coordinates_for_del += [(i_exc, j_exc) for i_exc in range(1, h-2) for j_exc in range(w-w_fl_obj, w-2)]
                                    else:
                                        coordinates_for_del = generate_coordinates_list(h-h_fl_obj, h-2, 1, w-2)
                                        coordinates_for_del += generate_coordinates_list(1, h-2, w-w_fl_obj, w-2)
                                    available_correcting_coordinates = delete_coordinates_from_list(coordinates_for_del,
                                                                                                    available_correcting_coordinates)
                                    border_coordinates_deleted = True
                            if len(available_correcting_coordinates) == 0:
                                placed = False; break
                        # Exclude the coordinates occupied by the placed object from the meshgrid (list with coordinates pares)
                        if placed:
                            if not numba_installed:
                                coordinates_for_del = [(i_exc, j_exc)
                                                       for i_exc in range(i_obj-additional_border, i_obj+h_fl_obj+additional_border)
                                                       for j_exc in range(j_obj-additional_border, j_obj+w_fl_obj+additional_border)]
                            else:
                                coordinates_for_del = generate_coordinates_list(i_obj-additional_border, i_obj+h_fl_obj+additional_border,
                                                                                j_obj-additional_border, j_obj+w_fl_obj+additional_border)
                            for del_coord in coordinates_for_del:
                                try:
                                    self.__available_coordinates.remove(del_coord)
                                    if only_within_scene:
                                        self.__restricted_coordinates.remove(del_coord)
                                except ValueError:
                                    pass
                            # Exclude placed object from binary placement mask
                            if not numba_installed:
                                self.__binary_placement_mask = set_binary_mask_coords_in_loop(self.__binary_placement_mask,
                                                                                              i_obj, i_obj+h_fl_obj, self.image.shape[0],
                                                                                              j_obj, j_obj+w_fl_obj, self.image.shape[1])
                            else:
                                self.__binary_placement_mask = set_binary_mask_coordinates(self.__binary_placement_mask,
                                                                                           i_obj, i_obj+h_fl_obj, self.image.shape[0],
                                                                                           j_obj, j_obj+w_fl_obj, self.image.shape[1])
                            fluo_obj.set_coordinates((i_obj, j_obj))  # if found place, place the object
                            filtered_fluo_obj.append(fluo_obj); placed_objects += 1  # collect for returning only placed objects
                            if verbose_info:
                                print("# of placed objects:", placed_objects, "out of", len(fluo_objects_l), flush=True)
                                print_out_elapsed_t(t_obj, operation=f"Placing #{placed_objects} object")
            if not overlapping:
                fluo_objects_l = filtered_fluo_obj.copy()  # convert list -> tuple for returning only placed objects
            if verbose_info:
                print_out_elapsed_t(t1, operation=f"Placing of {placed_objects} objects")
        return tuple(fluo_objects_l)

    # %% Put objects on the scene
    def put_objects_on(self, fluo_objects: tuple = (), save_objects: bool = True, save_only_objects_inside: bool = False,
                       rewrite_objects: bool = False):
        """
        Draw the provided objects on the scene.

        Where object profiles overlap, use the higher intensity at each pixel.

        Parameters
        ----------
        fluo_objects : tuple of FluorObj, optional
            Objects to draw. The default is an empty tuple.
        save_objects : bool, optional
            Save the provided objects in the scene's ``fluo_objects`` list. If False, clear the
            image before drawing and keep the existing saved list. The default is True.
        save_only_objects_inside : bool, optional
            When saving objects, save only those marked as within the image. The default is False.
        rewrite_objects : bool, optional
            When ``save_objects`` is True, replace the saved list used by ``recreate_scene()``. \n
            If the scene already has saved objects, their previously drawn pixels remain visible
            until the image is cleared. The default is False, which appends to the saved list.

        Returns
        -------
        None

        """
        if len(fluo_objects) > 0:
            if len(self.fluo_objects) == 0 or not save_objects:
                self.clear_scene()  # clear the scene before placing the objects only if there are no saved objects and the flag is False
            if self.__noise_added and self.denoised_image is not None:
                self.image = self.denoised_image.copy()  # use as the source image the noiseless initial image and add noise later
            for fluo_obj in fluo_objects:
                if fluo_obj.within_image and fluo_obj.casted_profile is not None and self.image is not None:
                    i_start, j_start = fluo_obj.external_upper_coordinates; i_size, j_size = fluo_obj.casted_profile.shape
                    h, w = self.image.shape  # for checking that the placing happening within the image
                    k = 0  # for counting on the profile
                    for i in range(i_start, i_start+i_size):
                        m = 0  # refresh starting column for counting on the object profile
                        for j in range(j_start, j_start+j_size):
                            if 0 <= i < h and 0 <= j < w:
                                if self.img_type == np.uint8 or self.img_type == np.uint16:
                                    if self.image[i, j] == 0:
                                        self.image[i, j] = fluo_obj.casted_profile[k, m]
                                    else:
                                        self.image[i, j] = max(self.image[i, j], fluo_obj.casted_profile[k, m])
                                else:  # float image type
                                    if self.image[i, j] < 1E-9:
                                        self.image[i, j] = fluo_obj.casted_profile[k, m]
                                    else:
                                        self.image[i, j] = max(self.image[i, j], fluo_obj.casted_profile[k, m])
                                if self.__image_cleared:
                                    self.__image_cleared = False
                            m += 1  # next column of the cast profile
                        k += 1  # next row of the cast profile
            if self.__noise_added and self.__noise_props is not None and self.image is not None:
                self.denoised_image = self.image.copy()  # put the image with newly placed objects as a noise-free one
                self.add_noise(*self.__noise_props)  # re-apply the used before noise properties
            if save_objects:
                l_fluo_objects = list(fluo_objects)  # conversion input tuple to the list
                if save_only_objects_inside:
                    l_fluo_objects = [fluo_obj for fluo_obj in l_fluo_objects if fluo_obj.within_image]
                if not rewrite_objects:
                    self.fluo_objects += l_fluo_objects  # concatenate 2 lists
                else:
                    self.fluo_objects = l_fluo_objects[:]  # copy the list

    def spread_objects_on(self, fluo_objects: tuple):
        """
        Compose 2 subsequent methods: self.put_objects_on(self.set_random_places(fluo_objects), save_objects=True).

        So, this method puts the provided objects, which are randomly spread on the scene, and saves them in the attribute.

        Parameters
        ----------
        fluo_objects : tuple \n
            Fluorescent objects, instances of FluorObj class, packed in a tuple. \n

        Returns
        -------
        None.

        """
        self.put_objects_on(fluo_objects=self.set_random_places(fluo_objects))

    def recreate_scene(self):
        """
        Redraw this scene's saved objects after the image has been cleared.

        Returns
        -------
        None.

        """
        if len(self.fluo_objects) > 0 and self.__image_cleared:
            self.put_objects_on(fluo_objects=tuple(self.fluo_objects), save_objects=False)
        elif not self.__image_cleared:
            if len(self.__warn_message) == 0:
                self.__warn_message = "\nThe scene is not blank (cleared), cannot recreate the scene"
                warnings.warn(self.__warn_message, stacklevel=2)
            elif self.__warn_message == "\nThe scene is not blank (cleared), cannot recreate the scene":
                self.__warn_message = ""
        elif len(self.fluo_objects) == 0:
            if len(self.__warn_message) == 0:
                self.__warn_message = "\nThere are no stored 'fluorescent' objects within this class instance"
                warnings.warn(self.__warn_message, stacklevel=2)
            elif self.__warn_message == "\nThere are no stored 'fluorescent' objects within this class instance":
                self.__warn_message = ""

    # %% Scene manipulation
    def show_scene(self, str_id: str = "", color_map: str = 'viridis', unique_plot_id: bool = True):
        """
        Show interactively the stored in the class scene (image) by plotting it using matplotlib.

        Parameters
        ----------
        str_id : str, optional \n
            Unique string id for plotting several plots with unique Figure() names. The default is "". \n
        color_map: str, optional \n
            Color map acceptable by matplotlib.pyplot.cm. Fallback is viridis color map. The default is 'viridis'. \n
        unique_plot_id: bool, optional \n
            Flag for adding to plot name some random integer id for preventing plots overlapping. The default is True. \n

        Returns
        -------
        None.

        """
        if self.image is not None:
            h, w = self.image.shape; height_width_ratio = h/w; default_image_size = 5.8; additional_id = ""
            if len(str_id) == 0:
                str_id = str(random.randint(1, 1000))
            elif unique_plot_id:
                additional_id = str(random.randint(1, 1000))
            if not plt.isinteractive():
                plt.ion()
            if self.__image_cleared:
                figure_name = "Blank UscopeScene " + str_id + " " + additional_id
            else:
                figure_name = "UscopeScene " + str_id + " " + additional_id
            plt.figure(figure_name, figsize=(default_image_size, default_image_size*height_width_ratio))
            try:
                plt.imshow(self.image, cmap=color_map, origin='upper')
            except ValueError:
                plt.imshow(self.image, cmap=plt.colormaps["viridis"], origin='upper')
            plt.axis('off'); plt.tight_layout()

    def clear_scene(self):
        """
        Reinitialize the scene to zero (plain dark background).

        Returns
        -------
        None.

        """
        if not self.__image_cleared:
            self.image = np.zeros(shape=(self.height, self.width), dtype=self.img_type)
            self.__binary_placement_mask = None; self.__image_cleared = True
            if self.__noise_added and self.denoised_image is not None:  # clear also stored noise-free image
                self.denoised_image = None; self.__noise_added = False

    def is_blank(self) -> bool:
        """
        Return True, if the scene (image) is blank (zeroed).

        Returns
        -------
        bool \n
            Value for designation of a blank scene. \n

        """
        return self.__image_cleared

    # %% Adding shot and detector noise
    def add_noise(self, seed: int | None = None, mean_g: int | float | None = None,
                  sigma_g: int | float | None = None, gain_p: float = 1.0) -> np.ndarray | None:
        """
        Add Poisson shot noise and Gaussian background noise to the scene.

        For each positive pixel, use its intensity as the mean of a Poisson sample, multiply
        that sample by ``gain_p``, and add a Gaussian background sample (see reference [3]). \n
        Zero-valued pixels receive only the background. Negative Gaussian samples are clipped
        to zero, and the result is capped at the maximum intensity for the scene's image type.
        Repeated calls generate noise from the saved noise-free image.

        Parameters
        ----------
        seed : int or None, optional
            Non-negative integer seed for reproducible sampling, including zero. The default,
            None, lets the random number generator choose a seed.
        mean_g : int, float or None, optional
            Finite, non-negative mean of the Gaussian background before clipping, in pixel intensity
            units. Zero centers the noise distribution at zero. \n
            The default, None, uses 12.5% of the highest pixel value in the noise-free scene.
        sigma_g : int, float or None, optional
            Finite, non-negative standard deviation of the Gaussian background, in pixel intensity
            units. Zero gives a constant background equal to ``mean_g``. \n
            The default, None, uses 33% of the effective ``mean_g``, including an explicitly supplied mean.
        gain_p : float, optional
            Finite, non-negative multiplier for the Poisson sample. Zero removes the Poisson
            contribution, leaving only the Gaussian background. The default is 1.0.

        Returns
        -------
        numpy.ndarray or None
            The scene image after adding noise. A cleared scene returns its blank image.
            Returns None if the scene has no image.

        References
        ----------
        [1] "Imaging in focus: An introduction to denoising bioimages in the era of deep learning", R.F. Laine,
        G. Jacquemet, A. Krull (2021) \n
        [2] Online Resource: https://bioimagebook.github.io/chapters/3-fluorescence/3-formation_noise/formation_noise.html  \n
        [3] "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise", M. Mäkitalo, A. Foi (2012) \n

        """
        if seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(seed)
        # Reject input negative noise properties
        if gain_p < 0.0 or (mean_g is not None and mean_g < 0.0 ) or (sigma_g is not None and sigma_g < 0.0):
            raise ValueError("All Noise Properties should have non-negative values")
        # Make the estimation of mean and sigma for a normal distribution to be based on the original noiseless image
        if self.__noise_added and self.denoised_image is not None:
            self.image = self.denoised_image.copy()  # since the the image used later for adding a noise
        elif not self.__noise_added and self.image is not None:
            self.denoised_image = self.image.copy()  # copy initial scene without noise
        # Adding noise pixelwise
        if not self.__image_cleared and self.image is not None:
            # Add the Gaussian noise (background)
            if mean_g is None:
                mean_g = 0.125*np.max(self.image)  # 12.5% of the max value
            if sigma_g is None:
                sigma_g = 0.33*mean_g  # 33% of the mean
            noisy_background = rng.normal(mean_g, sigma_g, size=self.image.shape)  # normally distributed noise on background
            noisy_background = np.where(noisy_background < 0.0, 0.0, noisy_background)  # check that all pixel values are positive
            # Substitute the calculated exact pixel value with the Poisson distributed one due to the properties of commonly used cameras
            h, w = self.image.shape; raw_pixels = np.zeros(shape=self.image.shape)
            # Generate and add noise pixelwise
            for i in range(h):
                for j in range(w):
                    if float(self.image[i, j]) > 0.0:
                        raw_pixels[i, j] = gain_p*rng.poisson(lam=self.image[i, j])  # save converted original value with the Poisson-distributed
                        raw_pixels[i, j] += noisy_background[i, j]  # add Gaussian noise
                        if raw_pixels[i, j] > self.max_pixel_value:
                            raw_pixels[i, j] = self.max_pixel_value  # check that the pixel values are still in range with the image type
                    else:
                        raw_pixels[i, j] = noisy_background[i, j] if noisy_background[i, j] < self.max_pixel_value else self.max_pixel_value
            self.__noise_props = (seed, mean_g, sigma_g, gain_p)  # retain the used noise properties
            # Casting the noisy image back to the original image format
            if self.img_type == 'uint16' or self.img_type is np.uint16 or self.img_type == 'uint8' or self.img_type is np.uint8:
                self.image = np.round(raw_pixels, 0).astype(self.img_type)
            else:
                self.image = raw_pixels.astype(self.img_type)
            self.__noise_added = True  # switch the flag for tracking that the noise has been added
        return self.image

    def remove_noise(self) -> np.ndarray | None:
        """
        Remove added previously noise by copying the stored in 'denoise_image' pixel content.

        Returns
        -------
        numpy.ndarray | None \n
            Initial scene without noise if it was saved. \n

        """
        if self.__noise_added and self.denoised_image is not None:
            self.image = self.denoised_image.copy(); self.__noise_added = False; self.denoised_image = None
        return self.image

    @staticmethod
    def noise2image(image: np.ndarray, seed: int | None = None, mean_g: int | float | None = None,
                    sigma_g: int | float | None = None, gain_p: float = 1.0) -> np.ndarray:
        """
        Return a copy of an image with Poisson shot noise and Gaussian background noise.

        For each positive pixel, use its intensity as the mean of a Poisson sample, multiply
        that sample by ``gain_p``, and add a Gaussian background sample (see reference [3]). \n
        Pixels with zero or negative intensity receive only the background. Negative Gaussian
        samples are clipped to zero, and the result is capped at the maximum intensity for
        the image type.

        Parameters
        ----------
        image : numpy.ndarray
            Two-dimensional image with dtype ``uint8``, ``uint16``, or ``float64``.
        seed : int or None, optional
            Non-negative integer seed for reproducible sampling, including zero. The default,
            None, lets the random number generator choose a seed.
        mean_g : int, float or None, optional
            Finite, non-negative mean of the Gaussian background before clipping, in pixel intensity
            units. Zero centers the distribution at zero. \n
            The default, None, uses 12.5% of the highest pixel value in the input image.
        sigma_g : int, float or None, optional
            Finite, non-negative standard deviation of the Gaussian background, in pixel intensity
            units. Zero gives a constant background equal to ``mean_g``. \n
            The default, None, uses 33% of the effective ``mean_g``, including an explicitly supplied mean.
        gain_p : float, optional
            Finite, non-negative multiplier for the Poisson sample. Zero removes the Poisson
            contribution, leaving only the Gaussian background. The default is 1.0.

        Returns
        -------
        numpy.ndarray
            Noisy image with the same shape and dtype as the input image.

        Raises
        ------
        ValueError
            If the input image has an unsupported dtype.

        References
        ----------
        [1] "Imaging in focus: An introduction to denoising bioimages in the era of deep learning", R.F. Laine,
        G. Jacquemet, A. Krull (2021) \n
        [2] Online Resource: https://bioimagebook.github.io/chapters/3-fluorescence/3-formation_noise/formation_noise.html  \n
        [3] "Optimal inversion of the generalized Anscombe transformation for Poisson-Gaussian noise", M. Mäkitalo, A. Foi (2012) \n

        """
        source_image = np.copy(image)  # to guarantee that input image is not modified
        max_pixel_value: np.integer | float
        # Initialize random generator using provided seed
        if seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(seed)
        # Reject input negative noise properties
        if gain_p < 0.0 or (mean_g is not None and mean_g < 0.0 ) or (sigma_g is not None and sigma_g < 0.0):
            raise ValueError("All Noise Properties should have non-negative values")
        # Add the Gaussian noise (background)
        if mean_g is None:
            mean_g = 0.125*np.max(source_image)  # 12.5% of the max value
        if sigma_g is None:
            sigma_g = 0.33*mean_g  # 33% of the mean
        noisy_background = rng.normal(mean_g, sigma_g, size=source_image.shape)  # normally distributed noise on background
        noisy_background = np.where(noisy_background < 0.0, 0.0, noisy_background)  # check that all pixel values are positive
        # Substitute the calculated exact pixel value with the Poisson distributed one due to the properties of commonly used cameras
        h, w = source_image.shape; raw_pixels = np.zeros(shape=source_image.shape, dtype=np.float64)
        # Define max pixel value
        if source_image.dtype == np.uint8:
            max_pixel_value = np.iinfo(np.uint8).max
        elif source_image.dtype == np.uint16:
            max_pixel_value = np.iinfo(np.uint16).max
        elif source_image.dtype == np.float64:
            max_pixel_value = 1.0
        else:
            raise ValueError("Supported image types: uint8, uint16 and float64. \n Convert the provided image to these types.")
        # Generate and add noise pixelwise, checking the calculated pixel value for consistency with the image type
        for i in range(h):
            for j in range(w):
                if float(source_image[i, j]) > 0.0:
                    raw_pixels[i, j] = gain_p*rng.poisson(lam=source_image[i, j])  # save converted original value with the Poisson-distributed
                    raw_pixels[i, j] += noisy_background[i, j]  # add Gaussian noise
                    if raw_pixels[i, j] > max_pixel_value:
                        raw_pixels[i, j] = max_pixel_value  # check that the pixel values are still in range with the image type
                else:
                    raw_pixels[i, j] = noisy_background[i, j] if noisy_background[i, j] < max_pixel_value else max_pixel_value
        # Casting the noisy image back to the original image format
        if source_image.dtype == np.uint8 or source_image.dtype == np.uint16:
            noisy_image = np.round(raw_pixels, 0).astype(source_image.dtype)
        else:
            noisy_image = raw_pixels.astype(source_image.dtype)
        return noisy_image

    # %% Image casting
    @classmethod
    def cast_image(cls, img: np.ndarray, option: str = "norm", suppress_warnings: bool = False) -> np.ndarray:
        """
        Cast an input image if only it contains some meaningful signal (SNR >= 5.0), not just noise or being flat (constant) image.

        Parameters
        ----------
        img : np.ndarray\n
            Input image as numpy array with real dtype.\n
        option : str, optional\n
            One of the options: 'neg.norm.', 'int8', 'int16', where:\n
            'neg.norm.' - outputs np.float64 image normalized to [-1.0, 1.0] ('negative normalized'); \n
            'int8' - outputs np.int8 image rescaled to [-127, 127] (int8 plus max range in a sense: [-max, max]); \n
            'int16' - outputs np.int16 image rescaled to [-32767, 32767] (int16 plus max range in a sense: [-max, max])\n
            'norm' - outputs np.float64, performs range normalization as follows: (1) making all pixels non-negative,\n
                    (2) normalization if only max pixel > 1.0 by dividing by it, assuming in other case that image is normalized\n
            'uint8' - (1) make normalization according to 'norm' rules, (2) scale to max uint8 value (255);\n
            'uint16' - (1) make normalization according to 'norm' rules, (2) scale to max uint16 value (65535);\n
            '0,1' - outputs np.float64, performs same operations as for 'norm' but divides anyway by non-zero (>= 1e-9) max pixel\n
                    note that this division can lead to noise amplification or dividing by hot pixel value \n
            'min-max' - outputs np.float64, performs full scale or min-max normalization (I - min(I))/(max(I) - min(I))\n
                        note that conversion is performed if max(I) - min(I) >= 1e-9;\n
            'z-score' - outputs np.float64, performs z-score normalization or statistical pixel values conversion (std units)\n
                        such as: mean(I) -> 0, var(I) -> 1 by (I - mean(I)) / std(I), if std(I) >= 1e-9\n

        suppress_warnings : bool, optional\n
            If True, this method won't throw any UserWarning, in particular about detected too noisy or flat image to be converted.\n

        Raises
        ------
        ValueError\n
            If the provided option not found in a list of available cast options.\n

        Returns
        -------
        np.ndarray\n
            Converted image.\n
        """
        target = img.copy().astype(np.float64)  # not operating on an input image as a reference
        option = option.replace(" ", "")  # prevent mistakes in typing, like "neg. norm."
        is_img_noisy, _info = UscopeScene.is_image_too_noisy(target)
        # Check for possible / common typos and correct selected option
        if option == "norm.":  # "norm." instead of "norm"
            option = "norm"
        elif option in ["0, 1", "(0, 1)", "(0,1)", "[0, 1]", "[0,1]"]:  # possible variations of "0,1" option key
            option = "0,1"
        elif option in ["min max", "minmax"]:
            option = "min-max"
        elif option in ["zscore", "z score"]:
            option = "z-score"
        # Make conversion depending on the provided option
        if option in cls.__cast_options and not is_img_noisy:
            if option == cls.__cast_options[0]:  # "neg.norm."
                minp = np.min(target); maxp = np.max(target)
                # Image already contains the negative values
                if minp < 0.0:
                    # Following logic applied: [-2.0, 0.0, 0.8] -> [-1.0, 0.0, 0.4] - not scaled to [-1.0, 1.0] but normalized to [-1.0, 1.0]
                    scale = max(abs(minp), abs(maxp))
                    if scale > 1.0:
                        target /= scale  # simplify the selection of the proper abs max pixel value for scaling
                    return target
                # Image has only positive values -> its pixel values should be shifted to the negative end
                else:
                    target -= 0.5*maxp  # shift image from [0.0 ... max] to [-0.5*max, 0.5*max]
                    maxp = np.max(target)
                    if maxp > 1.0:
                        target /= maxp  # should normalize target to [-1.0, 1.0]
                    # Check that pixel values are within the range
                    minp = np.min(target)
                    if minp < -1.0:
                        target /= np.abs(minp)
                    return target
            elif option == cls.__cast_options[1]:  # "int8"
                norm_neg_target = UscopeScene.cast_image(img, "neg.norm.")  # get normalized to [-1.0, 1.0] image
                norm_neg_target *= np.iinfo(np.int8).max  # just use uniform transform to [-127.0, 127.0]
                norm_neg_target = np.round(norm_neg_target, 0)  # prepare conversion to integer values
                return norm_neg_target.astype(np.int8)
            elif option == cls.__cast_options[2]:  # "int16"
                norm_neg_target = UscopeScene.cast_image(img, "neg.norm.")  # get normalized to [-1.0, 1.0] image
                norm_neg_target *= np.iinfo(np.int16).max  # just use uniform transform to [-32767.0, 32767.0]
                norm_neg_target = np.round(norm_neg_target, 0)  # prepare conversion to integer values
                return norm_neg_target.astype(np.int16)
            elif option == cls.__cast_options[3] or option == (cls.__cast_options[3] + "."):  # "norm"
                min_pixel = np.min(target)
                if min_pixel < 0.0:  # shift all pixel values to make them non-negative and check that max pixel allows normalization
                    target += np.abs(min_pixel)
                max_pixel = np.max(target)
                if max_pixel > 1.0:  # so, normalize only when values aren't in a range [0.0, 1.0] already
                    target /= max_pixel
                return target
            elif option == cls.__cast_options[4]:  # "uint8"
                norm_target = UscopeScene.cast_image(img, "norm")  # unified logic for normalizing image to [0.0, 1.0] range
                norm_target *= np.iinfo(np.uint8).max  # just use uniform transform to [0.0, 255.0]
                norm_target = np.round(norm_target, 0)
                return norm_target.astype(np.uint8)
            elif option == cls.__cast_options[5]:  # "uint16"
                norm_target = UscopeScene.cast_image(img, "norm"); norm_target *= np.iinfo(np.uint16).max
                norm_target = np.round(norm_target, 0)
                return norm_target.astype(np.uint16)
            elif option == cls.__cast_options[6]:  # "0,1"
                norm_target = UscopeScene.cast_image(img, "norm"); max_pixel = np.max(norm_target)
                if 1e-9 <= max_pixel < 1.0:  # Still limit to some meaningful non-zero level and divide if image not in a range [0.0, 1.0]
                    norm_target /= max_pixel
                return norm_target
            elif option == cls.__cast_options[7]:  # "min-max"
                min_pixel = np.min(target); max_pixel = np.max(target)
                if max_pixel - min_pixel != 0.0 and abs(max_pixel - min_pixel) >= 1e-9:
                    target = (target - min_pixel)/(max_pixel - min_pixel)
                return target
            elif option == cls.__cast_options[8]:   # "z-score"
                std = np.std(target)
                if abs(std) >= 1e-9:
                    target = (target - np.mean(target))/std
                return target
        elif option not in cls.__cast_options:
            raise ValueError(f"\nProvided option '{option}' not found among the supported options: {cls.__cast_options}")
        elif is_img_noisy:
            _convers = ""  # store performed conversion method
            # conversion strategy: round, clipping all excessive values for any integer conversion
            if option in [cls.__cast_options[1], cls.__cast_options[2], cls.__cast_options[4], cls.__cast_options[5]]:
                target = np.round(target)  # round for any integer conversion first
            # make for each case explicit conversion
            if option == cls.__cast_options[1]:   # "int8"
                target = np.clip(target, a_min=np.iinfo(np.int8).min, a_max=np.iinfo(np.int8).max); target = target.astype(np.int8)
                _convers = "Rounded, clipped to int8 range, casted to int8"
            elif option == cls.__cast_options[2]:  # "int16"
                target = np.clip(target, a_min=np.iinfo(np.int16).min, a_max=np.iinfo(np.int16).max); target = target.astype(np.int16)
                _convers = "Rounded, clipped to int16 range, casted to int16"
            elif option == cls.__cast_options[4]:  # "uint8"
                target = np.clip(target, a_min=np.iinfo(np.uint8).min, a_max=np.iinfo(np.uint8).max); target = target.astype(np.uint8)
                _convers = "Rounded, clipped to uint8 range, casted to uint8"
            elif option == cls.__cast_options[5]:  # "uint16"
                target = np.clip(target, a_min=np.iinfo(np.uint16).min, a_max=np.iinfo(np.uint16).max); target = target.astype(np.uint16)
                _convers = "Rounded, clipped to uint16 range, casted to uint16"
            elif option == cls.__cast_options[3]:  # "norm"
                minp = np.min(target)
                if minp < 0.0:
                    target += np.abs(minp); _convers = "Shifted by abs(min_pixel), casted to np.float64"
                else:
                    _convers = "Unchanged pixel values, casted to np.float64"
            elif option == cls.__cast_options[6]:  # "0,1"
                minp = np.min(target)
                if minp < 0.0:
                    target += np.abs(minp)
                maxp = np.max(target)
                if maxp >= 1e-9:
                    target /= maxp; _convers = "Shifted by abs(min_pixel), casted to np.float64, normalized to [0.0, 1.0] range"
                else:
                    _convers = "Shifted by abs(min_pixel), casted to np.float64, not normalized, max(I) < 1e-9"
            elif option == cls.__cast_options[7]:  # "min-max"
                min_pixel = np.min(target); max_pixel = np.max(target)
                if max_pixel - min_pixel != 0.0 and abs(max_pixel - min_pixel) >= 1e-9:
                    target = (target - min_pixel)/(max_pixel - min_pixel)
                    _convers = "Normalized as (I - min(I))/(max(I) - min(I))"
                else:
                    _convers = "Unchanged pixel values, casted to np.float64"
            elif option == cls.__cast_options[8]:   # "z-score"
                std = np.std(target)
                if abs(std) >= 1e-9:
                    target = (target - np.mean(target))/std; _convers = "Normalized as (I - mean(I))/std(I)"
                else:
                    _convers = "Unchanged pixel values, casted to np.float64"
            else:
                _convers = "Unchanged pixel values, casted to np.float64"
            if not suppress_warnings:
                _warn = f"\nImage is either flat (constant) or contains only noise, report: \n{_info}.\nConversion used: {_convers}"
                warnings.warn(_warn, stacklevel=2)
        return target

    @staticmethod
    def is_image_too_noisy(img: np.ndarray) -> tuple[bool, str]:
        """
        Check if the provided image contains some signal or just almost noise.

        "Too noisy" criteria: \n
        1. If SNR estimated, then image is "too noisy" for SNR < 5.0; \n
        2. If SNR hasn't been estimated, then image is "too noisy" if 99% percentile of all
        pixel values is less than selected absolute min. pixel value, which is selected
        between 1e-6, 1e-9, 1e-12 values based on max abs. pixel value of an input image.

        Parameters
        ----------
        img : np.ndarray \n
            Target image.

        Returns
        -------
        tuple[bool, str] \n
            First variable is True, if image is defined as containing noise only,\n
            second variable - report about the possible reasons if first is True.

        """
        target = img.copy().astype(np.float64); minp = np.min(target); _report = ""; _image_too_noisy = False; snr = 0.0
        if minp < 0.0:
            target += np.abs(minp)  # make all pixels non-negative
        # Automatically define absolute minimal pixel value empirically
        max_p6 = np.max(np.round(target, 6)); max_p9 = np.max(np.round(target, 9))
        if max_p6 > 0.0:
            abs_min_pixel_value = 1E-6
        elif max_p9 > 0.0:
            abs_min_pixel_value = 1E-9
        else:
            abs_min_pixel_value = 1E-12
        p1, p99 = np.percentile(target, [1, 99]); pixels_spread = p99 - p1  # estimates pixel amplitude
        if p99 >= abs_min_pixel_value:
            mad = np.median(np.abs(target - np.median(target))); sigma = 1.4826*mad  # estimates standard deviation based on MAD
            if sigma > 0.0:
                snr = pixels_spread / sigma  # estimates SNR of an image
            else:
                if pixels_spread > 0:
                    p25, p75 = np.percentile(target, [25, 75]); sigma = (p75 - p25) / 1.349  # use inter quantile estimation of sigma
                    if sigma > 0.0:
                        snr = pixels_spread / sigma  # estimates SNR of an image
                    else:
                        snr = pixels_spread / abs_min_pixel_value    # will produce huge SNR
        if p99 < abs_min_pixel_value:
            _report = f"99% Percentile in image ({p99}) is less than abs. min. pixel value({abs_min_pixel_value})"
            _image_too_noisy = True
        elif snr < 5.0:
            _report = f"Estimated SNR ({round(snr, 1)}) estimated is less than 5.0, noise prevails over signal or there is no signal"
            _image_too_noisy = True
        return _image_too_noisy, _report


# %% Object class definition
class FluorObj:
    """
    Modeling the fluorescent bright object with the specified type.

    It can be used for embedding it to the 'UscopeScene' class for building up the microscopic image.

    """

    # Class parameters
    shape_type: str = ""; border_type: str = ""; shape_method: str = ""; explicit_shape_name: str = ""
    profile: np.ndarray | None = None  # holds an image (profile) of the object
    __acceptable_shape_types: list = ['round', 'r', 'ellipse', 'el', 'curved', 'c']  # shape types of the object
    __acceptable_border_types: list = ['precise', 'pr', 'computed', 'co']; radius: float = 0.0; a: float = 0.0; b: float = 0.0
    typical_sizes: tuple = ()  # for storing descriptive parameters for curve describing the shape of the object
    # below - storing names of implemented computing functions for the define continuous shape
    __acceptable_shape_methods: list = ['gaussian', 'g', 'lorentzian', 'lor', 'derivative of logistic func.', 'dlogf', 'bump square',
                                        'bump2', 'bump cube', 'bump3', 'bump ^8', 'bump8', 'smooth circle', 'smcir', 'oversampled circle',
                                        'ovcir', 'undersampled circle', 'uncir', 'circle', 'c']
    valuable_round_shapes: list = ['bump cube', 'bump ^8', 'gaussian']   # more natural looking structures
    image_type: _ImageType | None = None
    center_shifts: tuple = (0.0, 0.0)   # subpixel shift of the center of the object
    casted_profile: np.ndarray | None = None  # cast profile to a normalized one for a provided image in a method
    __profile_cropped: bool = False  # flag for setting if the profile was cropped (zero pixel rows / columns removed)
    external_upper_coordinates: tuple = (0, 0)  # external image coordinates of the upper left pixel
    __external_image_sizes: tuple = (0, 0)   # sizes of an external image coordinates of the upper left pixel
    within_image: bool = False  # flag for checking that the profile is still within the image

    def __init__(self, typical_size: int | float | tuple[int | float, int | float, float],
                 center_shifts: tuple[int | float, int | float] = (0.0, 0.0), shape_type: str = 'round',
                 border_type: str = 'precise', shape_method: str = ''):
        """
        Initialize the class representation of a fluorescent object.

        The difference between used parameters can be observed by plotting of the calculated shapes (profiles) by get_shape() method.

        Parameters
        ----------
        typical_size : int, float or tuple \n
            Typical sizes of the object, e.g. for a bead - diameter (float or int - Real number in general),
            for ellipse - tuple with axes a, b and angle in radians (3 values). \n
        center_shifts : tuple, optional \n
            Shifts in pixels of the object center, should be less than 1px. The default is (0.0, 0.0). \n
        shape_type : str, optional \n
            Supported shape types: ['round', 'r', 'ellipse', 'el']. \n
            Currently implemented: 'round' or 'r' - for the circular bead object and 'ellipse' or 'el' - for the ellipse object.
            The default is 'round'. \n
        border_type : str, optional \n
            Type of intensity of the border pixels calculation. Supported border types: 'precise', 'pr', 'computed', 'co'. \n
            The 'computed' or 'co' type should be accompanied with the specification of the shape method parameter. \n
            The 'precise' or 'pr' type corresponds to the developed counting area of the pixel laying within
            the border (e.g., circular) of an object. \n
            Note that 'computed' type can be used only for 'round' objects. The default is 'precise'. \n
        shape_method : str, optional \n
            Shape method calculation, supported ones: ['round', 'r', 'ellipse', 'el']. The default is ''. \n

        Raises
        ------
        ValueError \n
            See the provided error description for details. \n

        Returns
        -------
        None.
        """
        # Sanity checks of the input values
        if shape_type in self.__acceptable_shape_types:
            self.shape_type = shape_type
        else:
            raise ValueError(f"Provided shape type '{shape_type}' not in acceptable list {self.__acceptable_shape_types}")
        if border_type in self.__acceptable_border_types:
            self.border_type = border_type
        else:
            raise ValueError(f"Provided border type '{border_type}' not in acceptable list {self.__acceptable_border_types}")
        # Checking typical sizes depending on the shape type
        if (shape_type == 'round' or shape_type == 'r') and isinstance(typical_size, (int, float)):
            typical_size = float(typical_size)  # assuming that the input parameter can be converted to the float type
            if typical_size < 1.0:
                raise ValueError(f"Expected typical size (radius) should be larger than 1px, provided: {typical_size}")
            else:
                self.radius = 0.5*typical_size
        elif (shape_type == 'round' or shape_type == 'r') and isinstance(typical_size, tuple):
            raise ValueError("\nFor 'round'-shaped objects expected typical size should be int or float, not tuple")
        else:
            if (self.shape_type == "ellipse" or self.shape_type == "el") and isinstance(typical_size, tuple):
                self.border_type = 'precise'  # default border type for ellipse shape calculation
                if len(typical_size) != 3:
                    raise ValueError("For ellipse particle expected length of typical size tuple is equal 3: (a, b, angle)")
                else:
                    a, b, angle = typical_size; max_size = max(a, b); min_size = min(a, b)
                    if max_size < 1.5 or min_size < 1.0:
                        raise ValueError("Expected sizes a, b should be positive, minimal is more than 1px and maximal is more than 1.5px"
                                         + f"Provided sizes: {a, b}")
                    if angle > 2.0*np.pi or angle < -2.0*np.pi:
                        raise ValueError("Expected angle should be in the range of [-2pi, 2pi]")
                    self.typical_sizes = typical_size
            else:
                if isinstance(typical_size, tuple):
                    if len(typical_size) <= 2:
                        raise ValueError("For curved particle expected length of typical size tuple is more than 2")
                    else:
                        self.typical_sizes = typical_size
                else:
                    raise ValueError("For curved particle expected typical size should be tuple with 3 or more defining sizes")
            if self.shape_type == "el":
                self.explicit_shape_name = 'ellipse'
        # Assigning the explicit border type for making full naming for plots
        if self.border_type == "computed" or self.border_type == "co":
            if shape_method in self.__acceptable_shape_methods:
                self.shape_method = shape_method
                if self.shape_method == 'g':
                    self.explicit_shape_name = 'gaussian'
                elif self.shape_method == 'lor':
                    self.explicit_shape_name = 'lorentzian'
                elif self.shape_method == 'dlogf':
                    self.explicit_shape_name = 'derivative of logistic func.'
                elif self.shape_method == 'bump2':
                    self.explicit_shape_name = 'bump square'
                elif self.shape_method == 'bump3':
                    self.explicit_shape_name = 'bump cube'
                elif self.shape_method == 'bump8':
                    self.explicit_shape_name = 'bump ^8'
                elif self.shape_method == 'smcir':
                    self.explicit_shape_name = 'smooth circle'
                elif self.shape_method == 'ovcir':
                    self.explicit_shape_name = 'oversampled circle'
                elif self.shape_method == 'uncir':
                    self.explicit_shape_name = 'undersampled circle'
                elif self.shape_method == 'c':
                    self.explicit_shape_name = 'circle'
            else:
                raise ValueError(f"Provided shape comp. method '{shape_method}' not in acceptable list {self.__acceptable_shape_methods}")
        # Check that explicit shape name is not empty
        if len(self.explicit_shape_name) == 0:
            if self.shape_type == "ellipse":
                self.explicit_shape_name = self.shape_type[:]
            elif self.border_type == "computed" or self.border_type == "co":
                self.explicit_shape_name = self.shape_method[:]
            elif self.border_type == "precise" or self.border_type == "pr":
                self.explicit_shape_name = "round"
        # Assuming that center shifts provided as the tuple with x shift, y shift floats in pixels
        if len(center_shifts) == 2:
            x_shift, y_shift = center_shifts
            if abs(x_shift) < 1.0 and abs(y_shift) < 1.0:
                self.center_shifts = center_shifts
            else:
                raise ValueError(f"One of the shifts '{center_shifts}' are more than 1px, but they are expected to be in the subpixel range")

    def get_shaping_functions(self):
        """
        Print out the implemented methods acceptable for the 'shape_method' parameter.

        Returns
        -------
        None.
        """
        methods = ""; i = 0
        while i <= len(self.__acceptable_shape_methods)-1:
            methods += "'" + self.__acceptable_shape_methods[i] + "'" + " or " + "'" + self.__acceptable_shape_methods[i+1] + "'" + "\n"
            i += 2
        info_str = ("The implemented types of continuous bell shape functions or acceptable variables for the 'shape_method' parameter "
                    + "(first - the long naming followed by the shortened version): \n" + methods)
        print(info_str, flush=True)

    # %% Calculate and plot shape
    def get_shape(self, center_shifts: tuple[int | float, int | float] | None = None,
                  accelerated: bool = False) -> np.ndarray | None:
        """
        Calculate and return 2D intensity normalized (to the range [0.0, 1.0]) distribution of the object shape.

        Parameters
        ----------
        center_shifts : tuple, optional \n
            Shifts in pixels of the object center, should be less than 1px. The default is None. \n
        accelerated : bool, optional \n
            Accelerate the computation by using numba library compilation utilities.
            If True, will raise warning if the numba library hasn't been installed in the environment. The default is False. \n

        Raises
        ------
        NotImplementedError \n
            For some set of allowed parameters for class initialization the calculation hasn't been yet implemented. \n

        References
        ----------
        Continuously shaped objects are created by adapting the functions from: \n
        [1] https://en.wikipedia.org/wiki/Bell-shaped_function \n
        'Precisely' shaped objects are created by the custom algorithm, which calculates part of an object still laying
        within the affected ('border') pixels. \n

        Returns
        -------
        np.ndarray | None \n
            2D shape of the object (intensity representation).

        """
        if center_shifts is not None and len(center_shifts) == 2:
            x_shift, y_shift = center_shifts
            if abs(x_shift) < 1.0 and abs(y_shift) < 1.0:
                self.center_shifts = center_shifts
            else:
                raise ValueError(f"One of the shifts '{center_shifts}' are more than 1px, "
                                 + "but the shifts are expected to be in a subpixel range")
        if (self.shape_type == "round" or self.shape_type == "r") and (self.border_type == "computed" or self.border_type == "co"):
            self.profile = continuous_shaped_bead(self.radius, self.center_shifts, bead_type=self.shape_method)
        elif (self.shape_type == "round" or self.shape_type == "r") and (self.border_type == "precise" or self.border_type == "pr"):
            if not accelerated:
                self.profile = discrete_shaped_bead(self.radius, self.center_shifts)
            elif numba_installed:
                self.profile = discrete_shaped_bead_acc(self.radius, self.center_shifts)
            else:
                if accelerated and not numba_installed:
                    __warn_message = "\nAcceleration isn't possible because 'numba' library not installed in the current environment"
                    warnings.warn(__warn_message, stacklevel=2)
                self.profile = discrete_shaped_bead(self.radius, self.center_shifts)
        elif self.shape_type == "ellipse" or self.shape_type == "el":
            sizes = (self.typical_sizes[0], self.typical_sizes[1]); ellipse_angle = self.typical_sizes[2]
            if not accelerated:
                self.profile = discrete_shaped_ellipse(sizes, ellipse_angle, self.center_shifts)
            elif numba_installed:
                self.profile = discrete_shaped_ellipse_acc(sizes, ellipse_angle, self.center_shifts)
            else:
                if accelerated and not numba_installed:
                    __warn_message = "\nAcceleration isn't possible because 'numba' library not installed in the current environment"
                    warnings.warn(__warn_message, stacklevel=2)
                self.profile = discrete_shaped_ellipse(sizes, ellipse_angle, self.center_shifts)
        else:
            raise NotImplementedError("This set of input parameters hasn't yet been implemented")
        self.__profile_cropped = False  # set it to the default value, the profile is uncropped
        return self.profile

    def get_casted_shape(self, max_pixel_value: int | float, image_type: _ImageType = 'uint8') -> np.ndarray | None:
        """
        Calculate cast from the computed normalized object shape.

        Parameters
        ----------
        max_pixel_value : int or float \n
            Maximum intensity or pixel value of the object. \n
        image_type : str or NumPy scalar type, optional \n
            Type for casting. The default is 'uint8'. \n

        Raises
        ------
        ValueError \n
            If the provided max_pixel_value doesn't correspond to the provided image type. \n

        Returns
        -------
        numpy.ndarray | None (designated as Union) \n
            Returns the cast profile or None if the normalized profile hasn't been calculated. \n

        """
        if image_type not in UscopeScene.acceptable_img_types:
            raise ValueError(f"Provided image type '{image_type}' not in the acceptable list of types: "
                             + str(UscopeScene.acceptable_img_types))
        if self.profile is not None:
            if image_type in ('uint8', np.uint8):
                if max_pixel_value > np.iinfo(np.uint8).max or max_pixel_value < 0:
                    raise ValueError(f"Provided max pixel value {max_pixel_value} isn't compatible with a provided image type: {image_type}")
                self.image_type = image_type; self.casted_profile = np.round(max_pixel_value * self.profile, 0).astype(np.uint8)
                return self.casted_profile
            elif image_type in ('uint16', np.uint16):
                if max_pixel_value > np.iinfo(np.uint16).max or max_pixel_value < 0:
                    raise ValueError(f"Provided max pixel value {max_pixel_value} isn't compatible with a provided image type: {image_type}")
                self.image_type = image_type; self.casted_profile = np.round(max_pixel_value*self.profile, 0).astype(np.uint16)
                return self.casted_profile
            elif image_type in ('float', np.float64):
                self.image_type = image_type; self.casted_profile = max_pixel_value*self.profile
                return self.casted_profile
            else:
                self.casted_profile = None; return self.casted_profile
        else:
            self.casted_profile = None; return self.casted_profile

    def crop_shape(self) -> np.ndarray | None:
        """
        Crop zero intensity parts (borders) of the computed profile.

        Returns
        -------
        numpy.ndarray | None \n
            2D cropped profile if initial profile has been generated before. \n

        """
        if self.profile is not None and not self.__profile_cropped:  # checking that the profile has been calculated and not cropped yet
            m, n = self.profile.shape; i_start = 0; j_start = 0; i_end = m; j_end = n; border_found = False
            for i in range(m):
                if np.max(self.profile[i, :]) > 0.0:
                    if not border_found:
                        border_found = True
                    continue
                else:
                    if not border_found:
                        i_start = i+1
                    else:
                        i_end = i; break
            border_found = False
            for j in range(n):
                if np.max(self.profile[:, j]) > 0.0:
                    if not border_found:
                        border_found = True
                    continue
                else:
                    if not border_found:
                        j_start = j+1
                    else:
                        j_end = j; break
            self.profile = self.profile[i_start:i_end, j_start:j_end]
            if self.casted_profile is not None:
                self.casted_profile = self.casted_profile[i_start:i_end, j_start:j_end]
            if i_start > 0 or j_start > 0 or i_end < m or j_end < n:
                self.__profile_cropped = True
        return self.profile

    # %% Plotting methods
    def plot_shape(self, str_id: str = "", color_map: str = 'viridis'):
        """
        Plot interactively the profile of the object computed by the get_shape() method along with the border of the object.

        Please note that the border will be plotted if the shape hadn't been cropped before.

        Parameters
        ----------
        str_id : str, optional \n
            Unique string id for plotting several plots with unique Figure() names. The default is "". \n
        color_map : str, optional \n
            Color map acceptable by matplotlib.pyplot.cm. Fallback is viridis color map. The default is 'viridis'. \n

        Returns
        -------
        None.

        """
        if not plt.isinteractive():
            plt.ion()
        if self.profile is not None:
            if self.__profile_cropped:
                naming = "Cropped Shape"
            else:
                naming = "Shape"
            if len(str_id) == 0:
                str_id = str(random.randint(1, 1000))
            plt.figure(f"{naming} with parameters: {self.explicit_shape_name}, {self.border_type}, center: {self.center_shifts} {str_id}")
            try:
                axes_img = plt.imshow(self.profile, cmap=color_map, origin='upper')
            except ValueError:
                axes_img = plt.imshow(self.profile, cmap=plt.colormaps["viridis"], origin='upper')
            plt.axis('off'); plt.colorbar(); plt.tight_layout()
            plot_patch = True  # flag for plotting the patch (Circle or Ellipse)
            m_center, n_center = 0.0, 0.0
            if not self.__profile_cropped:
                m_center, n_center = self.profile.shape  # image sizes
                if self.center_shifts[0] < 0.0 and (self.shape_type == "round" or self.shape_type == "r"):
                    m_center = m_center // 2 + self.center_shifts[0] + 1.0
                elif self.center_shifts[0] >= 0.0 or self.center_shifts[0] < 0.0:
                    m_center = m_center // 2 + self.center_shifts[0]
                if self.center_shifts[1] < 0.0 and (self.shape_type == "round" or self.shape_type == "r"):
                    n_center = n_center // 2 + self.center_shifts[1] + 1.0
                elif self.center_shifts[1] >= 0.0 or self.center_shifts[1] < 0.0:
                    n_center = n_center // 2 + self.center_shifts[1]
            else:
                plot_patch = False  # just prevent the plotting the patch on the cropped images
            if plot_patch:
                if self.shape_type == "round" or self.shape_type == "r":
                    axes_img.axes.add_patch(Circle((m_center, n_center), self.radius, edgecolor='red', linewidth=1.5, facecolor='none'))
                    axes_img.axes.plot(m_center, n_center, marker='.', linewidth=3, color='red')
                elif self.shape_type == "ellipse" or self.shape_type == "el":
                    axes_img.axes.add_patch(Ellipse((m_center, n_center), self.typical_sizes[0], self.typical_sizes[1],
                                                    angle=-self.typical_sizes[2]*180.0/np.pi,
                                                    edgecolor='red', facecolor='none', linewidth=1.75))
                    axes_img.axes.plot(m_center, n_center, marker='.', linewidth=3, color='red')

    def plot_cast_shape(self, str_id: str = ""):
        """
        Plot interactively the cast to the provided type profile of the object computed by the get_casted_shape() method.

        Parameters
        ----------
        str_id : str, optional \n
            Unique string id for plotting several plots with unique Figure() names. The default is "". \n

        Returns
        -------
        None.

        """
        if not plt.isinteractive():
            plt.ion()
        if self.casted_profile is not None:
            if len(str_id) == 0:
                str_id = str(random.randint(1, 1000))
            plt.figure(f"Casted shape with parameters: {self.explicit_shape_name}, {self.border_type}, center: {self.center_shifts} {str_id}")
            plt.imshow(self.casted_profile, cmap='gray', origin='upper'); plt.axis('off'); plt.colorbar(); plt.tight_layout()

    # %% Containing within the image checks
    def set_image_sizes(self, image_sizes: tuple):
        """
        Set containing this object image sizes packed in the tuple.

        Parameters
        ----------
        image_sizes : tuple \n
            Expected as (height, width). \n

        Raises
        ------
        ValueError \n
            If image sizes provided less than 2 pixels. \n

        Returns
        -------
        None.

        """
        h, w = image_sizes  # expecting packed height, width - also can be called with image.shape (np.ndarray.shape) attribute
        if h > 2 and w > 2:
            self.__external_image_sizes = (h, w)
        else:
            self.__external_image_sizes = (0, 0)  # put the default sizes for always getting False after setting coordinates
            raise ValueError("Height and width image is expected to be more than 2 pixels")

    def set_coordinates(self, coordinates: tuple) -> bool:
        """
        Set coordinates of the left upper coordinates of the profile.

        Parameters
        ----------
        coordinates : tuple \n
            As i - from rows, j - columns. \n

        Returns
        -------
        bool \n
            True if the image containing the profile (even partially). \n

        """
        # Expecting packed coordinates of the left upper pixel coordinates of a profile
        i, j = coordinates; self.external_upper_coordinates = coordinates
        if self.profile is not None:
            h, w = self.profile.shape; h_image, w_image = self.__external_image_sizes
            i_border_check = False; j_border_check = False  # flags for overall checking
            # Below - basic check that the profile still is within image, if even its borders still are in
            if (i < 0 <= i + h) or (i >= 0 and i - h < h_image):
                i_border_check = True
            if (j < 0 <= j + w) or (j >= 0 and j - w < w_image):
                j_border_check = True
            # Additional check that pixels of a shape is still not zero within the image (touching the scene only by border pixels)
            if (i < 0 and j < 0) or (i > h_image and j > w_image):
                additional_containing_check = False
                for i_c in range(i, i+h):
                    k = 0
                    for j_c in range(j, j+w):
                        m = 0
                        if 0 <= i_c < h_image and 0 <= j_c < w_image and self.profile[k, m] > 0.0:
                            additional_containing_check = True; break
                        m += 1
                    if additional_containing_check:
                        break
                    k += 1
            else:
                additional_containing_check = True
            self.within_image = (i_border_check and j_border_check and additional_containing_check)
        else:
            self.within_image = False  # explicit setting flag
        return self.within_image

    # %% Rewriting dunder methods for implementing sorting logic
    def __lt__(self, other) -> bool:
        """
        Implement '<' comparison operator for letting the default sorting method to work on list of instances.

        This method compares only shape sizes multiplication (m, n = self.profile.shape; m*n < other.profile.shape[0]*other.profile.shape[1]).

        Parameters
        ----------
        other : FluorObj \n
            Instance of FluorObj() comparison. \n

        Returns
        -------
        bool \n
            Result of profile sizes comparison. \n

        """
        if self.profile is not None and other.profile is not None:
            return self.profile.shape[0]*self.profile.shape[1] < other.profile.shape[0]*other.profile.shape[1]
        else:
            return False

    def __eq__(self, other) -> bool:
        """
        Implement '==' comparison operator for letting the default sorting method to work on list of instances.

        This method compares shape size (m, n = self.profile.shape; m == other.profile.shape[0] and n == other.profile.shape[1])
        and also explicit_shape_name attributes of two classes.

        Parameters
        ----------
        other : FluorObj  \n
            Instance of FluorObj() comparison. \n

        Returns
        -------
        bool \n
            Result of mentioned above attributes comparison. \n

        """
        if self.profile is not None and other.profile is not None:
            shape_type_check = self.explicit_shape_name == other.explicit_shape_name
            shape_sizes_check = (self.profile.shape[0] == other.profile.shape[0] and self.profile.shape[1] == other.profile.shape[1])
            return shape_sizes_check and shape_type_check
        else:
            return False


# %% Overall utility functions
def precompile_fluoscene():
    """
    Force compilation of computing functions for round and ellipse 'precise'-shaped objects in FluorObj class by 'numba' library.

    Note that compilation accelerates only functions of shape calculation, not placing objects on a scene.\n
    Compilation results are cached and stored on a local drive by 'numba' automatically, so it's enough to call this function once.\n

    Returns
    -------
    None.

    """
    if numba_installed:
        probe_obj = FluorObj(typical_size=2.0); probe_obj.get_shape(accelerated=True); del probe_obj  # for round shape
        probe_obj = FluorObj(shape_type='ellipse', typical_size=(2.65, 2.0, np.pi/6.0)); probe_obj.get_shape(accelerated=True); del probe_obj
    else:
        __warn_message = "\nAcceleration isn't possible because 'numba' library not installed in the current environment"
        warnings.warn(__warn_message, stacklevel=2)


def clean_fluoscene_cache() -> bool:
    """
    Clean local cache files created by numba after compilation of computation methods.

    Returns
    -------
    bool \n
        Flag if local cache is assumed (at least 8 cached files successfully removed) to be cleaned.

    """
    _local_cache_cleaned = False  # flag to show that local numba cache found and has been cleaned
    if numba_installed:
        root = Path(__file__).resolve().parent; cache_folder = root.joinpath("utils").joinpath("__pycache__")
        if cache_folder.exists() and cache_folder.is_dir():
            _n_cleaned = 0
            for obj in cache_folder.iterdir():
                if obj.is_file() and (obj.suffix == ".nbc" or obj.suffix == ".nbi"):
                    try:
                        obj.unlink(missing_ok=True); _n_cleaned += 1
                    except (PermissionError, OSError):
                        _n_cleaned = 0; break  # automatically breaks loop assuming that invalid permission is universal
            if _n_cleaned >= 8:  # 8 - minimal count of caches created by numba, assume that cache is cleaned if no error encountered
                _local_cache_cleaned = True
    return _local_cache_cleaned


# %% Define default export classes and methods used with import * statement (import * from fluoscenepy)
__all__ = ['UscopeScene', 'FluorObj', 'precompile_fluoscene', 'clean_fluoscene_cache']
