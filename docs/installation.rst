.. _installation-label:

Installation
============

This repository is built upon the `nerfstudio <https://github.com/nerfstudio-project/nerfstudio/>`_
library. For full functionality, it needs `colmap <https://colmap.github.io/>`_
and `ffmpeg <https://ffmpeg.org/>`_. Its low-memory training profiles use
PyTorch encodings and MLPs and do not require tiny-cuda-nn or CUDA extensions.
Install Nerfstudio following its `installation instructions <https://docs.nerf.studio/en/latest/quickstart/installation.html>`__.
Then install this repository:

.. code-block:: bash

    git clone https://github.com/AkerBP/seathru_nerf.git
    cd seathru_nerf
    pip install -e .

Then, install the command line completion via:

.. code-block:: bash

    ns-install-cli

To check the installation, type:

.. code-block:: bash

    seathru-train --help

If you see the help message, you are good to go! 🚀🚀🚀


Requirements
************

Use ``seathru-train`` to select a compatible CUDA GPU automatically or fall
back to CPU:

.. code-block:: bash

    seathru-train --device auto colmap --data <path_to_dataset> --images-path images_wb

The CPU and legacy-GPU profiles reduce ray batches, sampling, and network
capacity to lower memory use. They preserve the SeaThru rendering equations,
but their smaller models may affect reconstruction quality. A GTX 970M needs a
proprietary driver and a PyTorch CUDA build containing ``sm_50`` or ``sm_52``
kernels; newer builds may not support Maxwell. No tiny-cuda-nn extension or
CUDA extension build is needed for these profiles.

For a CPU-only PyTorch installation, install the CPU wheels before installing
Nerfstudio:

.. code-block:: bash

    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

For example, install PyTorch 2.2.2 with CUDA 11.8, then confirm that its build
contains Maxwell-compatible kernels before training:

.. code-block:: bash

    pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
    python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_arch_list())"

The original model configurations are summarised in the following table:

.. list-table::
   :header-rows: 1
   :widths: 20 40 10 10

   * - Method
     - Description
     - Memory
     - Quality
   * - ``seathru-nerf``
     - Larger model, used to produced results in report
     - ~23 GB
     - Best
   * - ``seathru-nerf-lite``
     - Smaller model
     - ~7 GB
     - Good

I recommend to use the ``seathru-nerf`` method as it was used to experiment and produce the results presented in the paper.
The ``seathru-nerf-lite`` still produces good results, but has not been tested on all scenes. If you happen to run into a
``CUDA_OUT_MEMORY_ERROR`` it is a sign that the available VRAM on the GPU is not enough. You can either use the smaller
model, decrease the batch size, do both or upgrade to a better GPU.