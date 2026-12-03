"""Run a project's commands or serving endpoints on remote accelerators through provider plugins.

A ``JobSpec`` states what a batch run executes: tasks, machine resources (accelerators, CPU cores,
memory), extras, JAX settings and mounts. A ``ServingSpec`` states what a long-running HTTP
inference service executes, with optional ``JaxRuntime`` (``None`` for non-JAX servers). Importing
this package imports no jax and no provider library.
"""

from substrax.compute.serving import (
    ENDPOINT_HANDLE_VERSION,
    EndpointHandle,
    EndpointState,
    EndpointStore,
    new_endpoint_id,
    read_serving_spec,
    ReadinessProbe,
    ReplicaPolicy,
    ServicePolicy,
    SERVING_SPEC_VERSION,
    ServingBackend,
    ServingSpec,
    StoredEndpoints,
)
from substrax.compute.spec import (
    Accelerator,
    example_tasks,
    ExampleMode,
    JOB_SPEC_VERSION,
    JobSpec,
    Mount,
    MountAccess,
    read_job_spec,
    recipe_tasks,
    Resources,
    Task,
)


__all__ = [
    "ENDPOINT_HANDLE_VERSION",
    "JOB_SPEC_VERSION",
    "SERVING_SPEC_VERSION",
    "Accelerator",
    "EndpointHandle",
    "EndpointState",
    "EndpointStore",
    "ExampleMode",
    "JobSpec",
    "Mount",
    "MountAccess",
    "ReadinessProbe",
    "ReplicaPolicy",
    "Resources",
    "ServicePolicy",
    "ServingBackend",
    "ServingSpec",
    "StoredEndpoints",
    "Task",
    "example_tasks",
    "new_endpoint_id",
    "read_job_spec",
    "read_serving_spec",
    "recipe_tasks",
]
