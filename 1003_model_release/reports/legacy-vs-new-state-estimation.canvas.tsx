import {
  BarChart,
  Callout,
  Card,
  CardBody,
  CardHeader,
  Grid,
  H1,
  H2,
  H3,
  LineChart,
  Pill,
  Row,
  Stack,
  Stat,
  Table,
  Text,
  useHostTheme,
} from "cursor/canvas";

const disks = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];
const oldPositionP90 = [2.05, 4.15, 6.39, 8.65, 10.22, 10.37, 8.17, 6.83, 5.32, 0.72];
const oldPoseP90 = [3.04, 6.17, 10.58, 13.44, 14.88, 11.34, 8.28, 6.32, 3.00, 1.42];
const newP90 = [2.42, 4.58, 7.95, 13.66, 19.37, 24.59, 22.14, 13.29, 5.65, 3.46];

const source =
  "Source: expData_newfolder.m · strict compatible pose subset n=8 · 300 Adam steps · +90° command convention · 5.4 mm target.";

export default function LegacyVsNewStateEstimation() {
  const theme = useHostTheme();
  return (
    <Stack
      gap={20}
      style={{
        padding: 24,
        maxWidth: 1180,
        margin: "0 auto",
        color: theme.text.primary,
      }}
    >
      <Stack gap={6}>
        <Row align="center" justify="space-between" wrap>
          <H1>旧网络与新网络：真实末端位姿状态估计</H1>
          <Pill active size="sm">目标：P90 ≤ 5.4 mm</Pill>
        </Row>
        <Text tone="secondary">
          三个冻结网络使用相同的实测末端位置、末端方向轴、控制先验和优化步数；中间碟片仅用于离线评分。
        </Text>
      </Stack>

      <Callout tone="warning" title="旧网络明显更好，但三个版本都没有通过 5.4 mm 的 P90 验收线">
        最好的旧版纯位置 Transformer 达到 8.47 mm，5.4 mm 内覆盖率为 73.8%；新 Cosserat Transformer 为 16.29 mm 和 51.2%。
      </Callout>

      <Grid columns={4} gap={18}>
        <Stat value="5.4 mm" label="整臂长度 2% 目标" tone="info" />
        <Stat value="8.47 mm" label="旧纯位置网络反演 P90" tone="warning" />
        <Stat value="9.74 mm" label="旧位置+方向网络反演 P90" tone="warning" />
        <Stat value="16.29 mm" label="新 Cosserat 网络反演 P90" tone="danger" />
      </Grid>

      <Grid columns="0.8fr 1.2fr" gap={20} align="start">
        <Card>
          <CardHeader trailing="单位：mm">整体 P90</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>80 个移动碟片点的三维误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：P90 三维位置误差（mm）</Text>
              <BarChart
                categories={["验收目标", "旧纯位置", "旧位置+方向", "新 Cosserat"]}
                series={[{ name: "P90", data: [5.4, 8.47, 9.74, 16.29], tone: "warning" }]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：目标或冻结前向网络
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>

        <Card>
          <CardHeader trailing="单位：mm">误差集中位置</CardHeader>
          <CardBody>
            <Stack gap={6}>
              <H3>逐碟片三维误差 P90</H3>
              <Text size="small" tone="tertiary">Y 轴：跨 8 个样本的逐碟片 P90（mm）</Text>
              <LineChart
                categories={disks}
                series={[
                  { name: "旧纯位置 + 末段切向", data: oldPositionP90, tone: "success" },
                  { name: "旧位置+方向头", data: oldPoseP90, tone: "warning" },
                  { name: "新 Cosserat", data: newP90, tone: "danger" },
                  { name: "5.4 mm 目标", data: disks.map(() => 5.4), tone: "info" },
                ]}
                height={330}
                valueSuffix=" mm"
                beginAtZero
              />
              <Text size="small" tone="tertiary" style={{ textAlign: "center" }}>
                X 轴：moving disk ID
              </Text>
              <Text size="small" tone="quaternary">{source}</Text>
            </Stack>
          </CardBody>
        </Card>
      </Grid>

      <Grid columns="1.2fr 0.8fr" gap={20} align="start">
        <Stack gap={10}>
          <H2>同条件结果</H2>
          <Table
            headers={["冻结前向网络", "反演后均值", "反演后 P90", "最大误差", "≤5.4 mm", "末端均值", "方向均值"]}
            rows={[
              ["旧纯位置；末段切向", "4.02 mm", "8.47 mm", "13.31 mm", "73.8%", "0.38 mm", "2.64°"],
              ["旧位置+方向头", "5.12 mm", "9.74 mm", "17.04 mm", "60.0%", "0.76 mm", "3.91°"],
              ["新 Cosserat", "7.51 mm", "16.29 mm", "27.29 mm", "51.2%", "2.07 mm", "10.06°"],
            ]}
            columnAlign={["left", "right", "right", "right", "right", "right", "right"]}
            rowTone={["success", "warning", "danger"]}
            striped
          />
          <Text size="small" tone="quaternary">{source}</Text>
        </Stack>

        <Stack gap={12}>
          <H2>如何解释</H2>
          <Callout tone="info" title="新网络的纯前向先验其实更接近实物">
            严格 8 组中，新网络纯前向 P90 是 23.72 mm，两个旧网络约为 57–58 mm；差距是在反向优化之后倒转的。
          </Callout>
          <Callout tone="warning" title="问题更像反演形状流形，而不只是前向拟合精度">
            旧纯位置网络在控制量修正后更容易形成接近真实中段的曲线，而且只有 5.0% 的角度修正触及 99% 边界；新模型为 37.5%。新模型的 Disk4–Disk8 仍有系统偏差，尤其 Disk6 的 P90 达 24.59 mm。
          </Callout>
          <Text>
            旧纯位置模型使用最后两个预测碟片的弦方向近似末端方向，因此与独立 tipDirection 并非完全相同物理量；它是当前三者中最好的基线，但还不能算通过验收。
          </Text>
        </Stack>
      </Grid>
    </Stack>
  );
}
