#include <time_integrator/higher_order_flag.h>
#include <finite_element/bdf/fem_bdf2_state.h>
#include <affine_body/bdf/abd_bdf2_state.h>
#include <finite_element/finite_element_method.h>
#include <affine_body/affine_body_dynamics.h>
#include <sim_engine.h>

namespace uipc::backend
{
template <>
class backend::SimSystemCreator<cuda::HigherOrderFlag>
{
  public:
    static U<cuda::HigherOrderFlag> create(SimEngine& engine)
    {
        auto scene = dynamic_cast<cuda::SimEngine&>(engine).world().scene();
        auto itype_attr = scene.config().find<std::string>("integrator/type");

        if(itype_attr->view()[0] == "bdf1")
        {
            return nullptr;  // Not a higher-order integrator
        }
        return uipc::make_unique<cuda::HigherOrderFlag>(engine);
    }
};
}  // namespace uipc::backend

namespace uipc::backend::cuda
{
REGISTER_SIM_SYSTEM(HigherOrderFlag);
void HigherOrderFlag::do_build() {}

void HigherOrderFlag::restart_after_state_write()
{
    if(m_fem)
        m_fem->resize(0);
    if(m_abd)
        m_abd->resize(0);
}

bool HigherOrderFlag::has_history() const
{
    return (!m_fem
            || std::as_const(*m_fem).x_n_1s().size() == m_fem->m_owner->xs().size())
           && (!m_abd
               || std::as_const(*m_abd).q_n_1s().size() == m_abd->m_owner->qs().size());
}
}  // namespace uipc::backend::cuda
