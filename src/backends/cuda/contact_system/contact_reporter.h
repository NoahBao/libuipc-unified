#pragma once
#include <sim_system.h>
#include <contact_system/global_contact_manager.h>
#include <dytopo_effect_system/dytopo_effect_reporter.h>

namespace uipc::backend::cuda
{
/**
 * @brief The layout of the contact gradients a reporter assembled last.
 *
 * A group holds the gradients of contacts with the same number of vertices,
 * stored contact by contact. The first side_a_size vertices of a contact form
 * one side, the others the opposite side; a half-plane contact has only side A.
 */
class ContactRowInfo
{
  public:
    struct Group
    {
        cuda_tool::CDoubletVectorView<Float, 3> gradients;
        // (vertex, half-plane) of half-plane contacts, else empty
        cuda_tool::CBufferView<Vector2i> PHs;
        IndexT                           row_size    = 0;
        IndexT                           side_a_size = 0;
        bool                             is_friction = false;

        SizeT row_count() const { return gradients.doublet_count() / row_size; }
    };

    void half_plane(cuda_tool::CDoubletVectorView<Float, 3> gradients,
                    cuda_tool::CBufferView<Vector2i>        PHs,
                    bool                                    is_friction)
    {
        add({gradients, PHs, 1, 1, is_friction});
    }

    // PT | EE | PE | PP gradients, in the order of the simplex reporters
    void simplex(cuda_tool::CDoubletVectorView<Float, 3> PT,
                 cuda_tool::CDoubletVectorView<Float, 3> EE,
                 cuda_tool::CDoubletVectorView<Float, 3> PE,
                 cuda_tool::CDoubletVectorView<Float, 3> PP,
                 bool                                    is_friction)
    {
        add({PT, {}, 4, 1, is_friction});
        add({EE, {}, 4, 2, is_friction});
        add({PE, {}, 3, 1, is_friction});
        add({PP, {}, 2, 1, is_friction});
    }

    const vector<Group>& groups() const noexcept { return m_groups; }

  private:
    void add(Group&& group)
    {
        if(group.gradients.doublet_count() > 0)
            m_groups.push_back(std::move(group));
    }

    vector<Group> m_groups;
};

class ContactReporter : public DyTopoEffectReporter
{
  public:
    using DyTopoEffectReporter::DyTopoEffectReporter;

    class BuildInfo
    {
      public:
    };

    class InitInfo
    {
      public:
    };

    class Impl
    {
      public:
        cuda_tool::CBufferView<Float>           energies;
        cuda_tool::CDoubletVectorView<Float, 3> gradients;
        cuda_tool::CTripletMatrixView<Float, 3> hessians;
    };

  protected:
    virtual void do_build(BuildInfo& info) = 0;
    virtual void do_init(InitInfo& info);
    // Describe the gradients of the last assembly.
    virtual void do_report_contact_rows(ContactRowInfo& info) = 0;

  private:
    friend class GlobalContactManager;
    friend class ContactVelocityFilter;
    void         init();  // only be called by GlobalContactManager
    virtual void do_build(DyTopoEffectReporter::BuildInfo&) final override;

    virtual EnergyComponentFlags component_flags() final override
    {
        return EnergyComponentFlags::Contact;
    }
    SizeT m_index = ~0ull;
    Impl  m_impl;
};
}  // namespace uipc::backend::cuda
