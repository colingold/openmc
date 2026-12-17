from openmc.cmfd import CMFDMesh


def test_cmfd_mesh_repr():
    # repr works before any attribute is set
    mesh = CMFDMesh()
    assert 'Lower left' in repr(mesh)
    mesh.mesh_type = 'rectilinear'
    assert 'X-grid' in repr(mesh)
