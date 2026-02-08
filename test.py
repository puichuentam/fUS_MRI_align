#!/usr/bin/env python
# coding: utf-8

# In[1]:


import ants
import numpy as np
import shutil

# ----------------------------
# 1. Load images
# ----------------------------
fixed = ants.image_read("/Users/chuen/fUSreg/Struct_extract.nii.gz")        # T1 post-contrast (brain)
moving = ants.image_read("/Users/chuen/fUSreg/reoriented_angio_ext.nii.gz") # fUS angio (vessels)


# In[2]:


# ----------------------------
# 2. Define landmarks (in voxel indices)
# ----------------------------
def vox2phys(img, points_vox):
    """
    Convert voxel indices -> physical coordinates for ANTsPy images.
    points_vox: list of [i,j,k] or Nx3 numpy array
    """
    pts = np.array(points_vox)
    spacing = np.array(img.spacing)
    origin = np.array(img.origin)
    direction = np.array(img.direction).reshape(3, 3)

    return origin + pts @ np.diag(spacing) @ direction.T

fixed_points_vox = [
    [129, 139, 162], # Top Left
    [129, 151, 162], # Top Right
    [129, 139, 153], # Bottom Left
    [129, 158, 149],  # Bottom Right
    [127, 151, 140],  # Tail
]

moving_points_vox = [
    [11, 32, 149], # Top Left
    [10, 72, 139], # Top Right
    [11, 33, 111], # Bottom Left
    [10, 76, 95],  # Bottom Right
    [11, 48, 82],  # Tail
]

fixed_points_phys  = vox2phys(fixed, fixed_points_vox)
moving_points_phys = vox2phys(moving, moving_points_vox)


# In[9]:


# ----------------------------
# 3. Create landmark-based initial transform
# ----------------------------
# Create landmark-based initial transform
lm_transform = ants.fit_transform_to_paired_points(
    fixed_points=fixed_points_phys,
    moving_points=moving_points_phys,
    transform_type="rigid"   # can also try "affine" if scaling needed
)

# Save to disk (so we can reuse it)
ants.write_transform(lm_transform, "landmark_rigid.mat")

# Apply initial transform
moving_init = ants.apply_transforms(
    fixed=fixed,                   # reference image
    moving=moving,                 # image to transform
    transformlist="landmark_rigid.mat"     # the rigid/affine transform(s)
)
ants.image_write(moving_init, "fus_landmark_init.nii.gz")


# In[10]:


# ----------------------------
# 4. Affine registration (refinement)
# ----------------------------
affine_reg = ants.registration(
    fixed=fixed,
    moving=moving,
    type_of_transform="Affine",
    initial_transform="landmark_rigid.mat",
    outprefix="fus_to_t1_affine_"
)


# In[11]:


# ----------------------------
# 5. Nonlinear SyN refinement
# ----------------------------
syn_reg = ants.registration(
    fixed=fixed,
    moving=moving,
    type_of_transform="SyN",
    initial_transform=affine_reg['fwdtransforms'],
    outprefix="fus_to_t1_syn_"
)


# In[12]:


# ----------------------------
# 6. Save outputs
# ----------------------------
ants.image_write(syn_reg['warpedmovout'], "Align_Extracted.nii.gz")

for i, tx_path in enumerate(syn_reg['fwdtransforms']):
    shutil.copy(tx_path, f"fus_to_t1_transform_{i}{'.nii.gz' if tx_path.endswith('.nii.gz') else '.mat'}")

print("Final warped image saved: Align_Extracted.nii.gz")
print("Transforms saved as fus_to_t1_transform_*.mat / *.nii.gz")

