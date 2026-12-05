"""Dışa aktarma. Sahip: Eren.

Plan:
    write_outputs(job_dir, mesh, texture, cameras, timings, warnings) -> None
        model.glb     dokulu, metre, kanonik çerçeve (docs/conventions.md), düzenlenmemiş
        metadata.json units, frame, vertex_map (GLB vertex → FLAME vertex; ZORUNLU), cameras, pivot,
                      inputs_used, timings, warnings (docs/api.md)
        export.zip    GLB + OBJ/MTL/PNG
"""
